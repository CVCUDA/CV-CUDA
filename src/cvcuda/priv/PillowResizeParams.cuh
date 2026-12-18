/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "PillowResizeMode.hpp"
#include "PillowResizePolicy.hpp"
#include "TensorAccessValidation.hpp"

#include <nvcv/DataType.hpp>
#include <nvcv/Exception.hpp>
#include <nvcv/ImageData.hpp>
#include <nvcv/TensorDataAccess.hpp>
#include <nvcv/TensorLayout.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

namespace cvcuda::priv::pillow {
namespace {

static void Require(bool condition, const char *message)
{
    if (!condition)
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, message);
}

static void CheckCuda(cudaError_t status)
{
    if (status != cudaSuccess)
        throw nvcv::Exception(nvcv::Status::ERROR_INTERNAL, cudaGetErrorString(status));
}

static size_t CheckedSize(size_t count, size_t stride)
{
    Require(stride == 0 || count <= std::numeric_limits<size_t>::max() / stride,
            "PillowResize workspace size overflow");
    return count * stride;
}

static size_t CheckedAdd(size_t first, size_t second)
{
    Require(second <= std::numeric_limits<size_t>::max() - first, "PillowResize storage extent overflow");
    return first + second;
}

static size_t Align(size_t size)
{
    Require(size <= std::numeric_limits<size_t>::max() - 255, "PillowResize workspace size overflow");
    return (size + 255) & ~size_t{255};
}

enum class Kind
{
    U8,
    U16,
    S32,
    F32
};
enum class Operation
{
    Copy,
    Nearest,
    Horizontal,
    Vertical,
    Reduce,
    Premultiply,
    Unpremultiply,
    LabStorage,
    SwapBytes
};

struct Format
{
    Kind kind;
    int  channels;
    int  bytes;
    bool swap;
};

static Format ModeFormat(NVCVPillowImageMode mode)
{
    switch (mode)
    {
    case NVCV_PILLOW_MODE_1:
    case NVCV_PILLOW_MODE_L:
    case NVCV_PILLOW_MODE_P:
        return {Kind::U8, 1, 1, false};
    case NVCV_PILLOW_MODE_LA:
    case NVCV_PILLOW_MODE_La:
    case NVCV_PILLOW_MODE_PA:
        return {Kind::U8, 2, 1, false};
    case NVCV_PILLOW_MODE_RGB:
    case NVCV_PILLOW_MODE_YCbCr:
    case NVCV_PILLOW_MODE_LAB:
    case NVCV_PILLOW_MODE_HSV:
        return {Kind::U8, 3, 1, false};
    case NVCV_PILLOW_MODE_RGBX:
    case NVCV_PILLOW_MODE_RGBA:
    case NVCV_PILLOW_MODE_RGBa:
    case NVCV_PILLOW_MODE_CMYK:
        return {Kind::U8, 4, 1, false};
    case NVCV_PILLOW_MODE_I:
        return {Kind::S32, 1, 4, false};
    case NVCV_PILLOW_MODE_F:
        return {Kind::F32, 1, 4, false};
    case NVCV_PILLOW_MODE_I16:
    case NVCV_PILLOW_MODE_I16L:
        return {Kind::U16, 1, 2, false};
    case NVCV_PILLOW_MODE_I16B:
    case NVCV_PILLOW_MODE_I16N:
        return {Kind::U16, 1, 2, true};
    }
    Require(false, "Unknown Pillow image mode");
    return {};
}

static nvcv::DataType ScalarType(Format format)
{
    switch (format.kind)
    {
    case Kind::U8:
        return nvcv::TYPE_U8;
    case Kind::U16:
        return nvcv::TYPE_U16;
    case Kind::S32:
        return nvcv::TYPE_S32;
    case Kind::F32:
        return nvcv::TYPE_F32;
    }
    return nvcv::TYPE_U8;
}

struct Tap
{
    int first;
    int count;
};

struct Stage
{
    Operation operation;
    int       width;
    int       height;
    int       left         = 0;
    int       top          = 0;
    int       extentWidth  = 0;
    int       extentHeight = 0;
    int       factorX      = 1;
    int       factorY      = 1;
    int64_t   horizontal   = 0;
    int64_t   vertical     = 0;
};

struct ImagePlan
{
    Format             format;
    std::vector<Stage> stages;
};

struct Axis
{
    int     inputSize;
    int     outputSize;
    int     filter;
    int     stride;
    double  start;
    double  stop;
    double  scale;
    double  support;
    int64_t taps;
    int64_t coefficients;
    Kind    kind;
    bool    directNearest;
};

struct Plan
{
    std::vector<ImagePlan>    images;
    std::vector<Axis>         axes;
    size_t                    tapCount         = 0;
    size_t                    coefficientCount = 0;
    size_t                    tapBytes         = 0;
    size_t                    tableBytes       = 0;
    size_t                    coreBytes        = 0;
    bool                      uniform          = true;
    int                       batchedFilter    = -1;
    std::array<size_t, 2>     scratchSizes{};
    NVCVWorkspaceRequirements requirements{};

    const ImagePlan &image(size_t sample) const
    {
        return images[sample];
    }
};

static double Support(int filter)
{
    if (filter == NVCV_INTERP_BOX)
        return 0.5;
    if (filter == NVCV_INTERP_CUBIC)
        return 2.0;
    if (filter == NVCV_INTERP_LANCZOS)
        return 3.0;
    return 1.0;
}

static int64_t AddAxis(Plan &plan, int inputSize, int outputSize, float start, float stop, int filter, Kind kind,
                       bool directNearest = false)
{
    if (kind == Kind::U16)
        kind = Kind::F32;
    double scale       = static_cast<double>(stop - start) / outputSize;
    double filterScale = std::max(scale, 1.0);
    double support     = filter == NVCV_INTERP_NEAREST ? 0.0 : Support(filter) * filterScale;
    Require(support < std::numeric_limits<int>::max() / 4, "PillowResize filter extent overflow");
    int stride = filter == NVCV_INTERP_NEAREST ? 0 : std::min(inputSize, 2 * static_cast<int>(std::ceil(support)) + 1);
    for (size_t index = 0; index < plan.axes.size(); ++index)
    {
        const Axis &axis = plan.axes[index];
        if (axis.inputSize == inputSize && axis.outputSize == outputSize && axis.filter == filter && axis.start == start
            && axis.stop == stop && axis.kind == kind && axis.directNearest == directNearest)
            return static_cast<int64_t>(index);
    }
    Axis axis{inputSize,
              outputSize,
              filter,
              stride,
              start,
              stop,
              scale,
              support,
              static_cast<int64_t>(plan.tapCount),
              static_cast<int64_t>(plan.coefficientCount),
              kind,
              directNearest};
    plan.tapCount         = CheckedAdd(plan.tapCount, outputSize);
    plan.coefficientCount = CheckedAdd(plan.coefficientCount, CheckedSize(outputSize, stride));
    Require(plan.coefficientCount <= size_t(std::numeric_limits<int64_t>::max()),
            "PillowResize coefficient offset overflow");
    plan.axes.push_back(axis);
    return static_cast<int64_t>(plan.axes.size() - 1);
}

__global__ void PrecomputeNearest(const __grid_constant__ Axis axis, Tap *taps)
{
    int64_t position = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (!axis.directNearest)
    {
        if (position != 0)
            return;
        double coordinate = __dadd_rn(axis.start, __dmul_rn(axis.scale, 0.5));
        for (int output = 0; output < axis.outputSize; ++output)
        {
            int source = coordinate < 0 ? -1 : coordinate >= axis.inputSize ? axis.inputSize : int(coordinate);
            taps[axis.taps + output] = {source, 1};
            coordinate               = __dadd_rn(coordinate, axis.scale);
        }
    }
    else if (position < axis.outputSize)
    {
        double coordinate = __dadd_rn(axis.start, __dmul_rn(position + 0.5, axis.scale));
        int    source     = coordinate < 0 ? -1 : coordinate >= axis.inputSize ? axis.inputSize : int(coordinate);
        taps[axis.taps + position] = {source, 1};
    }
}

template<class Filter>
static void PrecomputeAxis(cudaStream_t stream, const Axis &axis, Tap *taps, double *coefficients)
{
    using Coefficient = typename Filter::coefficient_type;
    Filter filter;
    size_t shared    = 256 * axis.stride * sizeof(typename Filter::work_type);
    bool   useShared = FitSharedMem<typename Filter::work_type>(shared);
    PrecomputeCoeffs<Filter><<<(axis.outputSize + 255) / 256, 256, shared, stream>>>(
        axis.inputSize, axis.start, axis.scale, std::max(axis.scale, 1.0), axis.support, axis.outputSize, axis.stride,
        filter, reinterpret_cast<int *>(taps + axis.taps),
        reinterpret_cast<Coefficient *>(coefficients + axis.coefficients), axis.kind == Kind::U8, useShared);
}

static void PrecomputeAxis(cudaStream_t stream, const Axis &axis, Tap *taps, double *coefficients)
{
    if (axis.filter == NVCV_INTERP_NEAREST)
        PrecomputeNearest<<<(axis.outputSize + 255) / 256, 256, 0, stream>>>(axis, taps);
    else
        DispatchFilter(
            static_cast<NVCVInterpolationType>(axis.filter),
            [&](auto tag)
            {
                using Filter = typename decltype(tag)::type;
                if (axis.kind == Kind::U8)
                    PrecomputeAxis<typename Filter::template Rebind<double, int>>(stream, axis, taps, coefficients);
                else if (axis.kind == Kind::S32 || axis.stride > kPillowFP32MaxTaps)
                    PrecomputeAxis<typename Filter::template Rebind<double>>(stream, axis, taps, coefficients);
                else
                    PrecomputeAxis<typename Filter::template Rebind<double, float>>(stream, axis, taps, coefficients);
            });
    CheckCuda(cudaGetLastError());
}

static void AddStage(ImagePlan &image, Stage stage)
{
    size_t pixels = CheckedSize(static_cast<size_t>(stage.width), stage.height);
    Require(CheckedSize(pixels, image.format.channels) <= size_t(std::numeric_limits<int64_t>::max()),
            "PillowResize pixel count overflow");
    if (stage.operation == Operation::Copy && stage.left == 0 && stage.top == 0 && !image.stages.empty()
        && image.stages.back().width == stage.width && image.stages.back().height == stage.height)
        return;
    image.stages.push_back(stage);
}

static void CoreResize(Plan &plan, ImagePlan &image, NVCVSize2D input, NVCVSize2D output,
                       const std::array<double, 4> &box, int filter)
{
    Require(output.w > 0 && output.h > 0, "PillowResize output dimensions must be positive");
    float left = box[0], top = box[1], right = box[2], bottom = box[3];
    Require(std::isfinite(left) && std::isfinite(top) && std::isfinite(right) && std::isfinite(bottom),
            "PillowResize box must be finite");
    Require(left >= 0 && top >= 0 && right <= input.w && bottom <= input.h && right >= left && bottom >= top,
            "PillowResize box is outside the source image or reversed");
    if (left == std::floor(left) && top == std::floor(top) && right - left == output.w && bottom - top == output.h)
    {
        Stage stage{Operation::Copy, output.w, output.h};
        stage.left = static_cast<int>(left);
        stage.top  = static_cast<int>(top);
        AddStage(image, stage);
        return;
    }
    if (filter == NVCV_INTERP_NEAREST)
    {
        Stage stage{Operation::Nearest, output.w, output.h};
        bool  directNearest = image.format.kind == Kind::U16;
        stage.horizontal    = AddAxis(plan, input.w, output.w, left, right, filter, image.format.kind, directNearest);
        stage.vertical      = AddAxis(plan, input.h, output.h, top, bottom, filter, image.format.kind, directNearest);
        AddStage(image, stage);
        return;
    }
    bool horizontal = output.w != input.w || left != 0 || right != input.w;
    bool vertical   = output.h != input.h || top != 0 || bottom != input.h;
    Kind kind       = image.format.swap ? Kind::S32 : image.format.kind;
    if (horizontal)
    {
        Stage stage{Operation::Horizontal, output.w, input.h};
        stage.horizontal = AddAxis(plan, input.w, output.w, left, right, filter, kind);
        AddStage(image, stage);
    }
    if (vertical)
    {
        Stage stage{Operation::Vertical, output.w, output.h};
        stage.vertical = AddAxis(plan, input.h, output.h, top, bottom, filter, kind);
        AddStage(image, stage);
    }
}

static void BuildImage(Plan &plan, ImagePlan &image, NVCVSize2D input, NVCVSize2D output,
                       const NVCVPillowResizeParams &params)
{
    Require(params.structSize == sizeof(params), "Invalid PillowResize parameter version/size");
    image.format = ModeFormat(params.mode);
    Require(input.w >= 0 && input.h >= 0, "Negative PillowResize input dimensions");
    Require(params.hasBox == 0 || params.hasBox == 1, "Invalid PillowResize hasBox flag");
    int filter = static_cast<int>(params.interpolation);
    if (filter == -1)
        filter = NVCV_INTERP_CUBIC;
    Require(filter == NVCV_INTERP_NEAREST || filter == NVCV_INTERP_BOX || filter == NVCV_INTERP_LINEAR
                || filter == NVCV_INTERP_CUBIC || filter == NVCV_INTERP_HAMMING || filter == NVCV_INTERP_LANCZOS,
            "Unsupported PillowResize interpolation");
    Require(params.reducingGap == 0 || params.reducingGap >= 1 || std::isnan(params.reducingGap),
            "PillowResize reducing_gap must be at least one");
    std::array<double, 4> box{0, 0, static_cast<double>(input.w), static_cast<double>(input.h)};
    if (params.hasBox)
        std::copy_n(params.box, 4, box.begin());
    if (output.w == input.w && output.h == input.h
        && box == std::array<double, 4>{0, 0, double(input.w), double(input.h)})
    {
        AddStage(image, {Operation::Copy, output.w, output.h});
        return;
    }
    Require(output.w > 0 && output.h > 0, "PillowResize output dimensions must be positive");
    for (double coordinate : box) Require(std::isfinite(coordinate), "PillowResize box must be finite");
    Require(
        box[0] >= 0 && box[1] >= 0 && box[2] <= input.w && box[3] <= input.h && box[2] >= box[0] && box[3] >= box[1],
        "Invalid PillowResize source box");
    if (params.mode == NVCV_PILLOW_MODE_1 || params.mode == NVCV_PILLOW_MODE_P)
        filter = NVCV_INTERP_NEAREST;
    bool alpha
        = filter != NVCV_INTERP_NEAREST && (params.mode == NVCV_PILLOW_MODE_RGBA || params.mode == NVCV_PILLOW_MODE_LA);
    bool lab = params.mode == NVCV_PILLOW_MODE_LAB
            && (filter != NVCV_INTERP_NEAREST || input.w == 0 || input.h == 0 || static_cast<float>(box[0]) >= input.w
                || static_cast<float>(box[1]) >= input.h);
    if (lab)
        AddStage(image, {Operation::LabStorage, input.w, input.h});
    if (alpha)
        AddStage(image, {Operation::Premultiply, input.w, input.h});
    if (!alpha && params.reducingGap != 0 && filter != NVCV_INTERP_NEAREST)
    {
        Require(!std::isnan(params.reducingGap), "PillowResize reducing_gap is NaN");
        int factorX = std::max(1, static_cast<int>((box[2] - box[0]) / output.w / params.reducingGap));
        int factorY = std::max(1, static_cast<int>((box[3] - box[1]) / output.h / params.reducingGap));
        if (factorX > 1 || factorY > 1)
        {
            Require(image.format.kind != Kind::U16, "Pillow 12.3.0 does not reduce I;16 images");
            double radiusX = (Support(filter) - 0.5) * ((box[2] - box[0]) / output.w);
            double radiusY = (Support(filter) - 0.5) * ((box[3] - box[1]) / output.h);
            int    left    = static_cast<int>(std::max(0.0, box[0] - radiusX));
            int    top     = static_cast<int>(std::max(0.0, box[1] - radiusY));
            int    right   = static_cast<int>(std::min(double(input.w), std::ceil(box[2] + radiusX)));
            int    bottom  = static_cast<int>(std::min(double(input.h), std::ceil(box[3] + radiusY)));
            Require(right > left && bottom > top, "Empty PillowResize reduction box");
            Stage stage{Operation::Reduce, (right - left - 1) / factorX + 1, (bottom - top - 1) / factorY + 1};
            stage.left         = left;
            stage.top          = top;
            stage.extentWidth  = right - left;
            stage.extentHeight = bottom - top;
            stage.factorX      = factorX;
            stage.factorY      = factorY;
            Require(int64_t(factorX) * factorY <= std::numeric_limits<int>::max() / 256,
                    "PillowResize reduction area exceeds the reference integer accumulator domain");
            AddStage(image, stage);
            input = {stage.width, stage.height};
            box   = {(box[0] - left) / factorX, (box[1] - top) / factorY, (box[2] - left) / factorX,
                     (box[3] - top) / factorY};
        }
    }
    bool swap = image.format.swap && filter != NVCV_INTERP_NEAREST;
    if (swap)
        AddStage(image, {Operation::SwapBytes, input.w, input.h});
    if (int64_t(input.h) > int64_t(input.w) * 100 && output.h < input.h)
    {
        CoreResize(plan, image, input, {input.w, output.h}, {0, box[1], double(input.w), box[3]}, filter);
        CoreResize(plan, image, {input.w, output.h}, output, {box[0], 0, box[2], double(output.h)}, filter);
    }
    else
    {
        CoreResize(plan, image, input, output, box, filter);
    }
    if (swap)
        AddStage(image, {Operation::SwapBytes, output.w, output.h});
    if (alpha)
        AddStage(image, {Operation::Unpremultiply, output.w, output.h});
    if (lab)
        AddStage(image, {Operation::LabStorage, output.w, output.h});
}

static Plan BuildPlan(int batchSize, const NVCVSize2D *input, const NVCVSize2D *output,
                      const NVCVPillowResizeParams *params, int numParams)
{
    Require(batchSize > 0 && input && output && params, "Invalid PillowResize batch arrays");
    Require(numParams == 1 || numParams == batchSize, "PillowResize parameter count must be one or batch size");
    Plan plan;
    plan.images.resize(batchSize);
    for (int sample = 0; sample < batchSize; ++sample)
    {
        BuildImage(plan, plan.images[sample], input[sample], output[sample], params[numParams == 1 ? 0 : sample]);
        const auto &param = params[numParams == 1 ? 0 : sample];
        plan.uniform      = plan.uniform && input[sample].w == input[0].w && input[sample].h == input[0].h
                    && output[sample].w == output[0].w && output[sample].h == output[0].h
                    && param.mode == params[0].mode && param.interpolation == params[0].interpolation
                    && param.reducingGap == params[0].reducingGap && param.hasBox == params[0].hasBox
                    && (!param.hasBox || std::equal(param.box, param.box + 4, params[0].box));
    }
    plan.tapBytes           = Align(CheckedSize(plan.tapCount, sizeof(Tap)));
    size_t coefficientBytes = Align(CheckedSize(plan.coefficientCount, sizeof(double)));
    Require(plan.tapBytes <= std::numeric_limits<size_t>::max() - coefficientBytes, "PillowResize table overflow");
    plan.tableBytes = plan.tapBytes + coefficientBytes;
    for (const auto &image : plan.images)
    {
        for (size_t step = 0; step + 1 < image.stages.size(); ++step)
        {
            const Stage &stage  = image.stages[step];
            size_t       pixels = CheckedSize(stage.width, stage.height);
            size_t       bytes  = Align(CheckedSize(pixels, image.format.channels * image.format.bytes));
            plan.scratchSizes[step % 2]
                = std::max(plan.scratchSizes[step % 2], CheckedSize(bytes, plan.uniform ? batchSize : 1));
        }
    }
    plan.requirements.pinnedMem = {0, 256};
    plan.requirements.cudaMem
        = {CheckedAdd(plan.tableBytes, CheckedAdd(plan.scratchSizes[0], plan.scratchSizes[1])), 256};
    if (plan.uniform && !plan.axes.empty() && plan.axes[0].filter != NVCV_INTERP_NEAREST)
    {
        int    width        = std::max(input[0].w, output[0].w);
        int    height       = std::max(input[0].h, output[0].h);
        Format format       = plan.image(0).format;
        double coefficients = std::ceil(CoeffRegionBytes(3, width, width, height, height, sizeof(double)));
        Require(std::isfinite(coefficients) && coefficients < static_cast<double>(std::numeric_limits<size_t>::max()),
                "PillowResize workspace size overflow");
        size_t pixels                  = CheckedSize(width, height);
        plan.coreBytes                 = Align(CheckedAdd(
                            static_cast<size_t>(coefficients),
                            CheckedAdd(CheckedSize(CheckedSize(pixels, batchSize), format.channels * format.bytes), kInterAlign)));
        plan.requirements.cudaMem.size = CheckedAdd(plan.requirements.cudaMem.size, plan.coreBytes);
    }
    bool batched       = batchSize <= 65535;
    int  commonFilter  = -1;
    int  maxInputWidth = 0, maxInputHeight = 0, maxOutputWidth = 0, maxOutputHeight = 0;
    for (int sample = 0; sample < batchSize; ++sample)
    {
        const auto &image = plan.image(sample);
        batched           = batched && image.stages.size() == 2 && image.format.kind == plan.image(0).format.kind
               && image.format.channels == plan.image(0).format.channels;
        if (image.stages.size() == 2)
        {
            const Stage &horizontal = image.stages[0];
            const Stage &vertical   = image.stages[1];
            batched
                = batched && horizontal.operation == Operation::Horizontal && vertical.operation == Operation::Vertical;
            if (horizontal.operation == Operation::Horizontal && vertical.operation == Operation::Vertical)
            {
                const Axis &axisX = plan.axes[horizontal.horizontal];
                const Axis &axisY = plan.axes[vertical.vertical];
                if (sample == 0)
                    commonFilter = axisX.filter;
                batched = batched && axisX.filter == commonFilter && axisY.filter == commonFilter && axisX.start == 0
                       && axisY.start == 0 && axisX.stop == static_cast<float>(input[sample].w)
                       && axisY.stop == static_cast<float>(input[sample].h);
            }
        }
        maxInputWidth   = std::max(maxInputWidth, input[sample].w);
        maxInputHeight  = std::max(maxInputHeight, input[sample].h);
        maxOutputWidth  = std::max(maxOutputWidth, output[sample].w);
        maxOutputHeight = std::max(maxOutputHeight, output[sample].h);
    }
    if (batched && maxInputHeight <= 65535 * 8 && maxOutputHeight <= 65535 * 8
        && CheckedSize(CheckedSize(CheckedSize(batchSize, maxInputHeight), maxOutputWidth),
                       plan.image(0).format.channels * plan.image(0).format.bytes)
               <= std::numeric_limits<int32_t>::max())
    {
        plan.batchedFilter = commonFilter;
        auto requirements  = VarShapeWorkspaceRequirements(batchSize, plan.image(0).format.channels, maxInputHeight,
                                                           maxInputWidth, maxOutputHeight, maxOutputWidth,
                                                           ClassifyElemType(ScalarType(plan.image(0).format)));
        plan.requirements  = MaxWorkspaceReq(plan.requirements, requirements);
    }
    return plan;
}

struct View
{
    unsigned char *data[4]{};
    int64_t        rowStride[4]{};
    int64_t        pixelStride[4]{};
    int            width  = 0;
    int            height = 0;
};

template<class Value>
__device__ Value Load(const View &view, int column, int row, int channel)
{
    if (column < 0 || row < 0 || column >= view.width || row >= view.height)
        return Value{};
    return *reinterpret_cast<const Value *>(view.data[channel] + row * view.rowStride[channel]
                                            + column * view.pixelStride[channel]);
}

template<class Value>
__device__ void Store(const View &view, int column, int row, int channel, Value value)
{
    *reinterpret_cast<Value *>(view.data[channel] + row * view.rowStride[channel] + column * view.pixelStride[channel])
        = value;
}

template<class Value>
__device__ Value Round(double value)
{
    if constexpr (std::is_same_v<Value, float>)
        return static_cast<float>(value);
    if constexpr (std::is_same_v<Value, int32_t>)
        return __double2int_rz(value >= 0 ? value + 0.5 : value - 0.5);
    return static_cast<Value>(fmin(65535.0, fmax(0.0, floor(value + 0.5))));
}

template<class Value>
__device__ Value AddSamples(Value left, Value right)
{
    if constexpr (std::is_same_v<Value, int32_t>)
        return static_cast<int32_t>(static_cast<uint32_t>(left) + static_cast<uint32_t>(right));
    else
        return left + right;
}

template<class Value>
__global__ void Process(const __grid_constant__ View inputBase, const __grid_constant__ View outputBase, Stage stage,
                        Format format, const Tap *taps, int64_t inputStride, int64_t outputStride)
{
    View input = inputBase, output = outputBase;
    int  channel = blockIdx.z % format.channels;
    int  sample  = blockIdx.z / format.channels;
    for (int band = 0; band < format.channels; ++band)
    {
        input.data[band] += sample * inputStride;
        output.data[band] += sample * outputStride;
    }
    int64_t column = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column >= output.width)
        return;
    for (int64_t row = int64_t(blockIdx.y) * blockDim.y + threadIdx.y; row < output.height;
         row += int64_t(blockDim.y) * gridDim.y)
    {
        Value     value{};
        Operation operation = stage.operation;
        if (operation == Operation::Copy)
        {
            value = Load<Value>(input, column + stage.left, row + stage.top, channel);
        }
        else if (operation == Operation::Nearest)
        {
            value
                = Load<Value>(input, taps[stage.horizontal + column].first, taps[stage.vertical + row].first, channel);
        }
        else if (operation == Operation::SwapBytes)
        {
            unsigned int component = Load<Value>(input, column, row, channel);
            value                  = static_cast<Value>((component >> 8) | ((component & 255) << 8));
        }
        else if (operation == Operation::LabStorage)
        {
            value = static_cast<Value>(static_cast<unsigned int>(Load<Value>(input, column, row, channel))
                                       ^ (channel == 0 ? 0U : 128U));
        }
        else if (operation == Operation::Premultiply || operation == Operation::Unpremultiply)
        {
            unsigned int component = Load<Value>(input, column, row, channel);
            unsigned int alpha     = Load<Value>(input, column, row, format.channels - 1);
            if (channel != format.channels - 1)
            {
                if (operation == Operation::Premultiply)
                {
                    unsigned int product = component * alpha + 128;
                    component            = (product + (product >> 8)) >> 8;
                }
                else if (alpha != 0 && alpha != 255)
                {
                    component = min(255u, component * 255u / alpha);
                }
            }
            value = static_cast<Value>(component);
        }
        else
        {
            int      factorX    = stage.factorX;
            int      factorY    = stage.factorY;
            int      startX     = stage.left + column * factorX;
            int      startY     = stage.top + row * factorY;
            int      width      = min(int64_t(factorX), int64_t(stage.extentWidth) - column * factorX);
            int      height     = min(int64_t(factorY), int64_t(stage.extentHeight) - row * factorY);
            double   sum        = 0;
            uint32_t integerSum = uint32_t(width * height / 2);
            if constexpr (std::is_same_v<Value, uint8_t>)
            {
                for (int offsetY = 0; offsetY < height; ++offsetY)
                    for (int offsetX = 0; offsetX < width; ++offsetX)
                        integerSum += Load<Value>(input, startX + offsetX, startY + offsetY, channel);
                uint32_t multiplier = __float2uint_rz(__fdiv_rn(16777216.0f, float(width * height)));
                value               = static_cast<Value>((integerSum * multiplier) >> 24);
            }
            else
            {
                bool full = width == stage.factorX && height == stage.factorY;
                if (full)
                {
                    for (int offsetY = 0; offsetY < height; offsetY += 2)
                    {
                        for (int offsetX = 0; offsetX < width; offsetX += 2)
                        {
                            Value partial = Load<Value>(input, startX + offsetX, startY + offsetY, channel);
                            if (offsetX + 1 < width)
                                partial = AddSamples(
                                    partial, Load<Value>(input, startX + offsetX + 1, startY + offsetY, channel));
                            if (offsetY + 1 < height)
                            {
                                partial = AddSamples(
                                    partial, Load<Value>(input, startX + offsetX, startY + offsetY + 1, channel));
                                if (offsetX + 1 < width)
                                    partial = AddSamples(partial, Load<Value>(input, startX + offsetX + 1,
                                                                              startY + offsetY + 1, channel));
                            }
                            sum += static_cast<double>(partial);
                        }
                    }
                }
                else
                {
                    for (int offsetY = 0; offsetY < height; ++offsetY)
                        for (int offsetX = 0; offsetX < width; ++offsetX)
                            sum += static_cast<double>(Load<Value>(input, startX + offsetX, startY + offsetY, channel));
                }
                value = Round<Value>(__dmul_rn(sum, 1.0 / (width * height)));
            }
        }
        Store(output, column, row, channel, value);
    }
}

template<class Value>
struct StridedView
{
    View    view;
    int     rows, cols, ch;
    int64_t rowOffset = 0;

    __device__ Value *ptr(int, int row, int column, int channel) const
    {
        return reinterpret_cast<Value *>(view.data[channel] + (row + rowOffset) * view.rowStride[channel]
                                         + column * view.pixelStride[channel]);
    }

    StridedView sliceRows(int64_t offset, int count) const
    {
        auto result = *this;
        result.rowOffset += offset;
        result.rows = count;
        return result;
    }
};

template<class Value, class Filter>
static void FilterStage(cudaStream_t stream, View input, View output, Stage stage, Format format, Tap *taps,
                        double *coefficients, const Axis &axis)
{
    using Coefficient = typename Filter::coefficient_type;
    StridedView<Value> source{input, input.height, input.width, format.channels};
    StridedView<Value> destination{output, output.height, output.width, format.channels};
    bool               horizontal = stage.operation == Operation::Horizontal;
    auto               weights    = reinterpret_cast<Coefficient *>(coefficients + axis.coefficients);
    auto               bounds     = reinterpret_cast<int *>(taps + axis.taps);
    PillowFilterRows<Value, Filter>(source, destination, horizontal, axis.stride, bounds, weights,
                                    std::is_same_v<Value, int32_t>, stream);
}

template<class Value>
static void Launch(cudaStream_t stream, View input, View output, Stage stage, Format format, Tap *taps,
                   double *coefficients, const Axis &axis, int batches, int64_t inputStride, int64_t outputStride)
{
    if (stage.operation == Operation::Horizontal || stage.operation == Operation::Vertical)
        DispatchFilter(static_cast<NVCVInterpolationType>(axis.filter),
                       [&](auto tag)
                       {
                           using Filter = typename decltype(tag)::type;
                           if constexpr (std::is_same_v<Value, uint8_t>)
                               FilterStage<Value, typename Filter::template Rebind<double, int>>(
                                   stream, input, output, stage, format, taps, coefficients, axis);
                           else if constexpr (std::is_same_v<Value, int32_t>)
                               FilterStage<Value, typename Filter::template Rebind<double>>(
                                   stream, input, output, stage, format, taps, coefficients, axis);
                           else
                           {
                               if (axis.kind == Kind::S32 || axis.stride > kPillowFP32MaxTaps)
                                   FilterStage<Value, typename Filter::template Rebind<double>>(
                                       stream, input, output, stage, format, taps, coefficients, axis);
                               else
                                   FilterStage<Value, typename Filter::template Rebind<double, float>>(
                                       stream, input, output, stage, format, taps, coefficients, axis);
                           }
                       });
    else
    {
        dim3 block(32, 8);
        dim3 grid((unsigned(output.width) + block.x - 1) / block.x,
                  std::min((unsigned(output.height) + block.y - 1) / block.y, 65535U), format.channels * batches);
        Process<Value><<<grid, block, 0, stream>>>(input, output, stage, format, taps, inputStride, outputStride);
    }
}

static void Launch(cudaStream_t stream, View input, View output, Stage stage, Format format, Tap *taps,
                   double *coefficients, const Axis &axis, int batches = 1, int64_t inputStride = 0,
                   int64_t outputStride = 0)
{
    switch (format.kind)
    {
    case Kind::U8:
        Launch<uint8_t>(stream, input, output, stage, format, taps, coefficients, axis, batches, inputStride,
                        outputStride);
        break;
    case Kind::U16:
        Launch<uint16_t>(stream, input, output, stage, format, taps, coefficients, axis, batches, inputStride,
                         outputStride);
        break;
    case Kind::S32:
        Launch<int32_t>(stream, input, output, stage, format, taps, coefficients, axis, batches, inputStride,
                        outputStride);
        break;
    case Kind::F32:
        Launch<float>(stream, input, output, stage, format, taps, coefficients, axis, batches, inputStride,
                      outputStride);
        break;
    }
    CheckCuda(cudaGetLastError());
}

static View PackedView(unsigned char *pointer, int width, int height, Format format, bool planar)
{
    View view;
    view.width  = width;
    view.height = height;
    for (int channel = 0; channel < format.channels; ++channel)
    {
        view.data[channel]        = pointer + channel * format.bytes * (planar ? int64_t(width) * height : 1);
        view.rowStride[channel]   = int64_t(width) * (planar ? 1 : format.channels) * format.bytes;
        view.pixelStride[channel] = (planar ? 1 : format.channels) * format.bytes;
    }
    return view;
}

static std::pair<uintptr_t, uintptr_t> Span(const View &view, int channel, Format format)
{
    uintptr_t start = reinterpret_cast<uintptr_t>(view.data[channel]);
    if (!view.width || !view.height)
        return {start, start};
    Require(start != 0, "PillowResize null image storage");
    Require(view.rowStride[channel] > 0 && view.pixelStride[channel] >= format.bytes,
            "PillowResize requires positive, non-overlapping strides");
    Require(view.pixelStride[channel] % format.bytes == 0 && view.rowStride[channel] % format.bytes == 0
                && start % format.bytes == 0,
            "PillowResize unaligned storage");
    size_t rowSpan = CheckedAdd(CheckedSize(view.width - 1, view.pixelStride[channel]), format.bytes);
    Require(static_cast<size_t>(view.rowStride[channel]) >= rowSpan, "PillowResize overlapping rows");
    size_t extent = CheckedSize(view.height - 1, view.rowStride[channel]);
    Require(rowSpan <= std::numeric_limits<size_t>::max() - extent, "PillowResize image extent overflow");
    extent += rowSpan;
    Require(start <= std::numeric_limits<uintptr_t>::max() - extent, "PillowResize pointer overflow");
    return {start, start + extent};
}

static bool ValidateViews(const std::vector<View> &input, const std::vector<View> &output, const Plan &plan)
{
    struct Range
    {
        uintptr_t first;
        uintptr_t last;
        size_t    sample;
        bool      planar;
    };

    std::vector<Range> sources, destinations;
    for (size_t sample = 0; sample < input.size(); ++sample)
    {
        Format format = plan.image(sample).format;
        for (int channel = 0; channel < format.channels; ++channel)
        {
            auto source      = Span(input[sample], channel, format);
            auto destination = Span(output[sample], channel, format);
            sources.push_back(
                {source.first, source.second, sample, input[sample].pixelStride[channel] == format.bytes});
            destinations.push_back(
                {destination.first, destination.second, sample, output[sample].pixelStride[channel] == format.bytes});
        }
    }
    auto intersects = [](const Range &first, const Range &second)
    {
        return first.first < second.last && second.first < first.last;
    };
    for (size_t index = 0; index < destinations.size(); ++index)
        for (size_t previous = 0; previous < index; ++previous)
            if (destinations[index].sample != destinations[previous].sample || destinations[index].planar)
                Require(!intersects(destinations[index], destinations[previous]),
                        "PillowResize overlapping destinations");
    for (const auto &source : sources)
        for (const auto &destination : destinations)
            if (intersects(source, destination))
                return true;
    return false;
}

static bool TensorCompatible(const std::vector<View> &views, Format format, bool planar, int64_t &sampleStride)
{
    const View &first = views[0];
    if (!first.width || !first.height)
        return false;
    if (first.rowStride[0] > std::numeric_limits<int>::max() / int64_t(first.height) / format.channels)
        return false;
    int64_t channelStride = format.channels > 1
                              ? reinterpret_cast<uintptr_t>(first.data[1]) - reinterpret_cast<uintptr_t>(first.data[0])
                              : format.bytes;
    if (channelStride < format.bytes || channelStride > std::numeric_limits<int>::max()
        || (!planar && channelStride != format.bytes))
        return false;
    sampleStride = first.rowStride[0] * first.height * (planar ? format.channels : 1);
    if (views.size() > 1)
    {
        if (reinterpret_cast<uintptr_t>(views[1].data[0]) <= reinterpret_cast<uintptr_t>(first.data[0]))
            return false;
        sampleStride = reinterpret_cast<uintptr_t>(views[1].data[0]) - reinterpret_cast<uintptr_t>(first.data[0]);
    }
    if (sampleStride <= 0 || sampleStride > std::numeric_limits<int>::max() / int64_t(views.size()))
        return false;
    int64_t span
        = (views.size() - 1) * sampleStride + (format.channels - 1) * channelStride + first.rowStride[0] * first.height;
    if (span > std::numeric_limits<int>::max())
        return false;
    for (size_t sample = 0; sample < views.size(); ++sample)
        for (int channel = 0; channel < format.channels; ++channel)
            if (views[sample].rowStride[channel] != first.rowStride[0]
                || views[sample].pixelStride[channel] != int64_t(format.bytes) * (planar ? 1 : format.channels)
                || reinterpret_cast<uintptr_t>(views[sample].data[channel])
                       != reinterpret_cast<uintptr_t>(first.data[0]) + sample * sampleStride + channel * channelStride)
                return false;
    return true;
}

static nvcv::TensorDataStridedCuda TensorData(View view, Format format, int batches, int64_t sampleStride, bool planar)
{
    nvcv::TensorLayout      layout = planar ? nvcv::TENSOR_NCHW : nvcv::TENSOR_NHWC;
    std::array<int64_t, 4>  shape  = planar ? std::array<int64_t, 4>{batches, format.channels, view.height, view.width}
                                            : std::array<int64_t, 4>{batches, view.height, view.width, format.channels};
    int64_t                 channelStride = format.channels > 1
                                              ? reinterpret_cast<uintptr_t>(view.data[1]) - reinterpret_cast<uintptr_t>(view.data[0])
                                              : format.bytes;
    NVCVTensorBufferStrided buffer{};
    buffer.basePtr    = reinterpret_cast<NVCVByte *>(view.data[0]);
    buffer.strides[0] = sampleStride;
    buffer.strides[1] = planar ? channelStride : view.rowStride[0];
    buffer.strides[2] = planar ? view.rowStride[0] : view.pixelStride[0];
    buffer.strides[3] = planar ? view.pixelStride[0] : channelStride;
    return nvcv::TensorDataStridedCuda(nvcv::TensorShape(shape.data(), 4, layout), ScalarType(format), buffer);
}

static bool RunUniform(cudaStream_t stream, unsigned char *device, const Plan &plan, const std::vector<View> &inputs,
                       const std::vector<View> &outputs)
{
    if (!plan.uniform || inputs[0].height > 65535 * 8 || outputs[0].height > 65535 * 8
        || plan.coreBytes > size_t(std::numeric_limits<int32_t>::max()))
        return false;
    Format  format = plan.image(0).format;
    bool    planar = format.channels > 1 && inputs[0].pixelStride[0] == format.bytes;
    int64_t inputStride, finalStride;
    if (inputs.size() > 65535U / format.channels || !TensorCompatible(inputs, format, planar, inputStride)
        || !TensorCompatible(outputs, format, planar, finalStride))
        return false;
    auto taps         = reinterpret_cast<Tap *>(device);
    auto coefficients = device ? reinterpret_cast<double *>(device + plan.tapBytes) : nullptr;
    for (const Axis &axis : plan.axes)
        if (axis.filter == NVCV_INTERP_NEAREST)
            PrecomputeAxis(stream, axis, taps, coefficients);
    View        input   = inputs[0];
    int         batches = inputs.size();
    const auto &stages  = plan.image(0).stages;
    for (size_t step = 0; step < stages.size(); ++step)
    {
        Stage  stage      = stages[step];
        bool   horizontal = stage.operation == Operation::Horizontal;
        bool   vertical   = stage.operation == Operation::Vertical;
        size_t lastStep   = step;
        if ((horizontal || vertical) && step + 2 == stages.size()
            && stages[step + 1].operation == (horizontal ? Operation::Vertical : Operation::Horizontal))
            lastStep = step + 1;
        Stage   last         = stages[lastStep];
        View    output       = lastStep + 1 == stages.size()
                                 ? outputs[0]
                                 : PackedView(device + plan.tableBytes + (lastStep % 2 ? plan.scratchSizes[0] : 0), last.width,
                                              last.height, format, planar);
        int64_t outputStride = lastStep + 1 == stages.size()
                                 ? finalStride
                                 : int64_t(last.width) * last.height * format.channels * format.bytes;
        if (horizontal || vertical)
        {
            std::array<double, 4> box{0, 0, double(input.width), double(input.height)};
            int                   filter = 0;
            for (size_t axisStep = step; axisStep <= lastStep; ++axisStep)
            {
                const Stage &pass           = stages[axisStep];
                bool         horizontalPass = pass.operation == Operation::Horizontal;
                const Axis  &axis           = plan.axes[horizontalPass ? pass.horizontal : pass.vertical];
                box[horizontalPass ? 0 : 1] = axis.start;
                box[horizontalPass ? 2 : 3] = axis.stop;
                filter                      = axis.filter;
            }
            auto inputData    = TensorData(input, format, batches, inputStride, planar);
            auto outputData   = TensorData(output, format, batches, outputStride, planar);
            auto inputAccess  = nvcv::TensorDataAccessStridedImagePlanar::Create(inputData);
            auto outputAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(outputData);
            Require(inputAccess && outputAccess, "PillowResize invalid intermediate tensor");
            bool fullBox = box == std::array<double, 4>{0, 0, double(input.width), double(input.height)};
            DispatchFilter(static_cast<NVCVInterpolationType>(filter),
                           [&](auto tag)
                           {
                               using Filter   = typename decltype(tag)::type;
                               auto workspace = device + plan.requirements.cudaMem.size - plan.coreBytes;
                               if (format.swap)
                                   pillow_resize_v2<typename Filter::template Rebind<double>, std::uint16_t>(
                                       *inputAccess, *outputAccess, workspace, false, 0., false, planar, stream,
                                       fullBox ? nullptr : box.data());
                               else
                                   pillow_resize_filter<Filter>(*inputAccess, *outputAccess, workspace,
                                                                ClassifyElemType(ScalarType(format)), planar, stream,
                                                                fullBox ? nullptr : box.data());
                           });
        }
        else if (output.width && output.height)
        {
            if (stage.operation == Operation::Nearest)
            {
                stage.horizontal = plan.axes[stage.horizontal].taps;
                stage.vertical   = plan.axes[stage.vertical].taps;
            }
            Launch(stream, input, output, stage, format, taps, coefficients, {}, batches, inputStride, outputStride);
        }
        input       = output;
        inputStride = outputStride;
        step        = lastStep;
    }
    return true;
}

static void Run(cudaStream_t stream, const NVCVWorkspace &workspace, const Plan &plan, const std::vector<View> &inputs,
                const std::vector<View> &outputs)
{
    Require(!ValidateViews(inputs, outputs, plan), "PillowResize source/destination overlap");
    size_t required = plan.requirements.cudaMem.size;
    Require(workspace.cudaMem.req.size >= required, "PillowResize workspace too small");
    auto device = static_cast<unsigned char *>(workspace.cudaMem.data);
    Require(required == 0 || (device && reinterpret_cast<uintptr_t>(device) % 256 == 0),
            "PillowResize workspace must be CUDA-accessible and aligned");
    if (workspace.cudaMem.ready)
        CheckCuda(cudaStreamWaitEvent(stream, workspace.cudaMem.ready));
    if (RunUniform(stream, device, plan, inputs, outputs))
    {
        if (workspace.cudaMem.ready)
            CheckCuda(cudaEventRecord(workspace.cudaMem.ready, stream));
        return;
    }
    auto taps         = reinterpret_cast<Tap *>(device);
    auto coefficients = device ? reinterpret_cast<double *>(device + plan.tapBytes) : nullptr;
    for (const Axis &axis : plan.axes)
    {
        PrecomputeAxis(stream, axis, taps, coefficients);
    }
    for (size_t sample = 0; sample < inputs.size(); ++sample)
    {
        const ImagePlan &image = plan.image(sample);
        View             input = inputs[sample];
        for (size_t step = 0; step < image.stages.size(); ++step)
        {
            Stage stage  = image.stages[step];
            View  output = step + 1 == image.stages.size()
                             ? outputs[sample]
                             : PackedView(device + plan.tableBytes + (step % 2 ? plan.scratchSizes[0] : 0), stage.width,
                                          stage.height, image.format, false);
            if (output.width && output.height)
            {
                Axis axis{};
                if (stage.operation == Operation::Horizontal)
                    axis = plan.axes[stage.horizontal];
                else if (stage.operation == Operation::Vertical)
                    axis = plan.axes[stage.vertical];
                else if (stage.operation == Operation::Nearest)
                {
                    stage.horizontal = plan.axes[stage.horizontal].taps;
                    stage.vertical   = plan.axes[stage.vertical].taps;
                }
                Launch(stream, input, output, stage, image.format, taps, coefficients, axis);
            }
            input = output;
        }
    }
    if (workspace.cudaMem.ready)
        CheckCuda(cudaEventRecord(workspace.cudaMem.ready, stream));
}

static View TensorView(const nvcv::TensorDataAccessStridedImagePlanar &access, int sample, Format format)
{
    View view;
    view.width  = access.numCols();
    view.height = access.numRows();
    if (!view.width || !view.height)
        return view;
    Require(access.rowStride() > 0 && access.colStride() > 0 && access.chStride() > 0,
            "PillowResize requires positive strides");
    size_t rowBytes    = CheckedAdd(CheckedSize(view.width - 1, access.colStride()), format.bytes);
    size_t planeBytes  = CheckedAdd(CheckedSize(view.height - 1, access.rowStride()), rowBytes);
    size_t channelSpan = CheckedSize(format.channels - 1, access.chStride());
    size_t imageBytes  = CheckedAdd(planeBytes, channelSpan);
    Require(imageBytes <= size_t(std::numeric_limits<int64_t>::max()), "PillowResize image offset overflow");
    bool planar = access.numPlanes() > 1;
    if (planar)
        Require(access.chStride() >= int64_t(planeBytes), "PillowResize overlapping channel planes");
    else
        Require(
            access.chStride() >= format.bytes && access.colStride() >= int64_t(CheckedAdd(channelSpan, format.bytes)),
            "PillowResize overlapping packed channels");
    if (access.numSamples() > 1)
    {
        Require(access.sampleStride() >= int64_t(imageBytes), "PillowResize overlapping samples");
        size_t extent = CheckedAdd(CheckedSize(access.numSamples() - 1, access.sampleStride()), imageBytes);
        Require(extent <= size_t(std::numeric_limits<int64_t>::max()), "PillowResize sample offset overflow");
        Require(reinterpret_cast<uintptr_t>(access.sampleData(0)) <= std::numeric_limits<uintptr_t>::max() - extent,
                "PillowResize sample pointer overflow");
    }
    for (int channel = 0; channel < format.channels; ++channel)
    {
        view.data[channel] = reinterpret_cast<unsigned char *>(access.sampleData(sample)) + channel * access.chStride();
        view.rowStride[channel]   = access.rowStride();
        view.pixelStride[channel] = planar && view.width == 1 ? format.bytes : access.colStride();
    }
    return view;
}

struct ImageFormatInfo
{
    nvcv::ImageFormat format;
    Format            expected;
    int               planes;
    int64_t           pixelStrides[4]{};
};

static ImageFormatInfo PrepareImageFormat(nvcv::ImageFormat format, Format expected)
{
    int planes = format.numPlanes();
    Require(format.numChannels() == expected.channels && (planes == 1 || planes == expected.channels),
            "PillowResize image mode/channel mismatch");
    ImageFormatInfo info{format, expected, planes};
    auto            scalarType = ScalarType(expected);
    for (int channel = 0; channel < expected.channels; ++channel)
    {
        int planeIndex = planes == 1 ? 0 : channel;
        if (planes != 1 || channel == 0)
        {
            auto dtype = format.planeDataType(planeIndex);
            Require(dtype.channelType(0) == scalarType, "PillowResize image mode/dtype mismatch");
            for (int band = 1; band < dtype.numChannels(); ++band)
                Require(dtype.channelType(band) == scalarType, "PillowResize requires uniform channel types");
        }
        info.pixelStrides[channel] = format.planePixelStrideBytes(planeIndex);
    }
    return info;
}

static View ImageView(const nvcv::ImageDataStridedCuda &data, const ImageFormatInfo &info)
{
    View view;
    view.width  = data.size().w;
    view.height = data.size().h;
    for (int channel = 0; channel < info.expected.channels; ++channel)
    {
        const auto &plane = data.plane(info.planes == 1 ? 0 : channel);
        Require(plane.width == view.width && plane.height == view.height,
                "PillowResize does not accept subsampled planes");
        view.data[channel]
            = reinterpret_cast<unsigned char *>(plane.basePtr) + (info.planes == 1 ? channel * info.expected.bytes : 0);
        view.rowStride[channel]   = plane.rowStride;
        view.pixelStride[channel] = info.pixelStrides[channel];
    }
    return view;
}

} // namespace

NVCVWorkspaceRequirements Requirements(int batchSize, const NVCVSize2D *inputSizes, const NVCVSize2D *outputSizes,
                                       const NVCVPillowResizeParams *params, int numParams)
{
    return BuildPlan(batchSize, inputSizes, outputSizes, params, numParams).requirements;
}

static void SubmitTensor(cudaStream_t stream, const NVCVWorkspace &workspace, const nvcv::TensorDataStridedCuda &input,
                         const nvcv::TensorDataStridedCuda &output, const NVCVPillowResizeParams *params, int numParams)
{
    auto inputAccess  = nvcv::TensorDataAccessStridedImagePlanar::Create(input);
    auto outputAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(output);
    Require(inputAccess && outputAccess, "PillowResize requires an image tensor layout");
    auto layout = input.layout();
    Require((layout == nvcv::TENSOR_HWC || layout == nvcv::TENSOR_NHWC || layout == nvcv::TENSOR_CHW
             || layout == nvcv::TENSOR_NCHW)
                && output.layout() == layout,
            "PillowResize input/output layouts must match");
    Require(inputAccess->numSamples() == outputAccess->numSamples(), "PillowResize sample counts differ");
    int                     count = inputAccess->numSamples();
    std::vector<NVCVSize2D> inputSizes(count, {inputAccess->numCols(), inputAccess->numRows()});
    std::vector<NVCVSize2D> outputSizes(count, {outputAccess->numCols(), outputAccess->numRows()});
    Plan                    plan = BuildPlan(count, inputSizes.data(), outputSizes.data(), params, numParams);
    std::vector<View>       inputs, outputs;
    inputs.reserve(count);
    outputs.reserve(count);
    for (int sample = 0; sample < count; ++sample)
    {
        Format format = plan.image(sample).format;
        Require(input.dtype() == ScalarType(format) && output.dtype() == input.dtype(),
                "PillowResize mode/dtype mismatch");
        Require(inputAccess->numChannels() == format.channels && outputAccess->numChannels() == format.channels,
                "PillowResize mode/channel mismatch");
        inputs.push_back(TensorView(*inputAccess, sample, format));
        outputs.push_back(TensorView(*outputAccess, sample, format));
    }
    Run(stream, workspace, plan, inputs, outputs);
}

void Submit(cudaStream_t stream, const NVCVWorkspace &workspace, const nvcv::Tensor &input, const nvcv::Tensor &output,
            const NVCVPillowResizeParams *params, int numParams)
{
    auto inputData  = input.exportData<nvcv::TensorDataStridedCuda>();
    auto outputData = output.exportData<nvcv::TensorDataStridedCuda>();
    Require(inputData && outputData, "PillowResize requires CUDA-accessible strided tensors");
    SubmitTensor(stream, workspace, *inputData, *outputData, params, numParams);
}

static void SubmitImages(cudaStream_t stream, const NVCVWorkspace &workspace, const nvcv::ImageBatchVarShape &input,
                         const nvcv::ImageBatchVarShape &output, const NVCVPillowResizeParams *params, int numParams)
{
    Require(input.numImages() == output.numImages(), "PillowResize batch sizes differ");
    int count = input.numImages();
    Require(count > 0 && params, "Invalid PillowResize batch arrays");
    Require(numParams == 1 || numParams == count, "PillowResize parameter count must be one or batch size");
    std::vector<NVCVSize2D>        inputSizes, outputSizes;
    std::vector<View>              inputs, outputs;
    std::optional<ImageFormatInfo> formatInfo;
    inputSizes.reserve(count);
    outputSizes.reserve(count);
    inputs.reserve(count);
    outputs.reserve(count);
    std::optional<ImageHandleBatch> inputHandles, outputHandles;
    if (numParams == 1)
    {
        Require(params[0].structSize == sizeof(params[0]), "Invalid PillowResize parameter version/size");
        ModeFormat(params[0].mode);
        inputHandles.emplace(input.handle(), count);
        outputHandles.emplace(output.handle(), count);
    }
    for (int sample = 0; sample < count; ++sample)
    {
        const auto &param = params[numParams == 1 ? 0 : sample];
        Require(param.structSize == sizeof(param), "Invalid PillowResize parameter version/size");
        Format expected    = ModeFormat(param.mode);
        auto   source      = inputHandles ? inputHandles->exportData(sample).cast<nvcv::ImageDataStridedCuda>()
                                          : input[sample].exportData<nvcv::ImageDataStridedCuda>();
        auto   destination = outputHandles ? outputHandles->exportData(sample).cast<nvcv::ImageDataStridedCuda>()
                                           : output[sample].exportData<nvcv::ImageDataStridedCuda>();
        Require(source && destination, "PillowResize requires CUDA-accessible pitch-linear images");
        Require(source->format() == destination->format(), "PillowResize input/output image formats differ");
        if (!formatInfo || formatInfo->format != source->format() || formatInfo->expected.kind != expected.kind
            || formatInfo->expected.channels != expected.channels)
            formatInfo = PrepareImageFormat(source->format(), expected);
        inputSizes.push_back(source->size());
        outputSizes.push_back(destination->size());
        inputs.push_back(ImageView(*source, *formatInfo));
        outputs.push_back(ImageView(*destination, *formatInfo));
    }
    Plan plan    = BuildPlan(count, inputSizes.data(), outputSizes.data(), params, numParams);
    bool batched = plan.batchedFilter >= 0 && input.uniqueFormat() && input.uniqueFormat() == output.uniqueFormat();
    for (int sample = 0; batched && sample < count; ++sample)
        for (int channel = 0; channel < plan.image(sample).format.channels; ++channel)
            for (const View *view : {&inputs[sample], &outputs[sample]})
            {
                auto span = Span(*view, channel, plan.image(sample).format);
                batched   = batched && span.second - span.first <= std::numeric_limits<int32_t>::max();
            }
    if (batched)
    {
        Require(!ValidateViews(inputs, outputs, plan), "PillowResize source/destination overlap");
        Require(workspace.cudaMem.req.size >= plan.requirements.cudaMem.size && workspace.cudaMem.data
                    && reinterpret_cast<uintptr_t>(workspace.cudaMem.data) % 256 == 0,
                "PillowResize workspace too small or unaligned");
        Require(workspace.hostMem.req.size >= plan.requirements.hostMem.size && workspace.hostMem.data,
                "PillowResize host workspace too small");
        RunPillowResizeVarShape(input, output, static_cast<NVCVInterpolationType>(plan.batchedFilter), stream,
                                workspace);
    }
    else
        Run(stream, workspace, plan, inputs, outputs);
}

void Submit(cudaStream_t stream, const NVCVWorkspace &workspace, const nvcv::ImageBatchVarShape &input,
            const nvcv::ImageBatchVarShape &output, const NVCVPillowResizeParams *params, int numParams)
{
    SubmitImages(stream, workspace, input, output, params, numParams);
}

} // namespace cvcuda::priv::pillow

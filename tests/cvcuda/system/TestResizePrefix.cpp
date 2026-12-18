// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <common/DeviceBuffer.hpp>
#include <cuda_runtime.h>
#include <cvcuda/OpResize.hpp>
#include <dlfcn.h>
#include <gtest/gtest.h>
#include <nvcv/Image.hpp>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/ImageData.hpp>
#include <nvcv/ImageFormat.hpp>
#include <nvcv/Status.h>

#include <algorithm>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct HandleRange
{
    int begin;
    int count;
};

struct RecordingState
{
    bool                     recording            = false;
    int                      exports              = 0;
    int                      validationRangeCount = -1;
    std::vector<HandleRange> ranges;

    static RecordingState &Get()
    {
        static RecordingState state;
        return state;
    }
};

class RegressionFailure : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

void Require(bool condition, const char *message)
{
    if (!condition)
        throw RegressionFailure(message);
}

int RefCount(const nvcv::Image &image)
{
    int count = 0;
    Require(nvcvImageRefCount(image.handle(), &count) == NVCV_SUCCESS, "refcount API failed");
    return count;
}

void CheckInvalidValidation(const RecordingState &state, NVCVStatus status, std::string_view message, int imageCount,
                            int invalidIndex, bool expectPrefix)
{
    Require(status == NVCV_ERROR_INVALID_ARGUMENT, "wrong invalid-source status");
    Require(message == "Linear interpolation requires source dimensions of at least 2x2",
            "wrong error message or precedence");
    Require(state.exports == 0, "export called before complete LINEAR input validation");
    Require(!state.ranges.empty(), "real handle fetch interposition not observed");
    if (!expectPrefix)
        return;

    Require(state.ranges.front().begin == 0 && state.ranges.front().count == 1,
            "first-image validation retained more than one handle");
    int next = 1;
    for (size_t index = 1; index < state.ranges.size(); ++index)
    {
        Require(state.ranges[index].begin == next && state.ranges[index].count == std::min(32, imageCount - next),
                "suffix handle range skipped or duplicated images");
        next += state.ranges[index].count;
    }
    const int expectedEnd = invalidIndex == 0 ? 1 : std::min(imageCount, 1 + 32 * ((invalidIndex - 1) / 32 + 1));
    Require(next == expectedEnd, "validation fetched handles after the first invalid chunk");
}

void CheckValidValidation(const RecordingState &state, NVCVStatus status, cudaStream_t stream, int imageCount,
                          bool expectPrefix)
{
    Require(status == NVCV_SUCCESS, "valid LINEAR input failed");
    Require(cudaStreamSynchronize(stream) == cudaSuccess, "valid submit sync failed");
    Require(state.validationRangeCount > 0, "validation range boundary not observed");
    if (!expectPrefix)
        return;

    Require(state.ranges.front().begin == 0 && state.ranges.front().count == 1, "valid input missing one-image prefix");
    int next = 1;
    for (int index = 1; index < state.validationRangeCount; ++index)
    {
        Require(state.ranges[index].begin == next && state.ranges[index].count == std::min(32, imageCount - next),
                "valid input suffix range skipped or duplicated images");
        next += state.ranges[index].count;
    }
    Require(next == imageCount, "valid suffix validation omitted images");
}

void CheckOutputs(const std::vector<nvcv::Image> &outputs, const std::vector<int> &originalOutputReferences,
                  int invalidIndex)
{
    for (size_t index = 0; index < outputs.size(); ++index)
    {
        Require(RefCount(outputs[index]) == originalOutputReferences[index], "output handle leaked");
        auto                       data = outputs[index].exportData<nvcv::ImageDataStridedCuda>();
        std::vector<unsigned char> pixels(64);
        Require(cudaMemcpy2D(pixels.data(), 8, data->plane(0).basePtr, data->plane(0).rowStride, 8, 8,
                             cudaMemcpyDeviceToHost)
                    == cudaSuccess,
                "output read failed");
        const unsigned char expected = invalidIndex >= 0 ? 0xA5 : 0;
        for (unsigned char value : pixels)
            Require(value == expected, "output differs from sentinel or zero-image gold");
    }
}

void RunCase(int imageCount, int invalidIndex, bool invalidHeight, bool shortOutput, bool expectPrefix)
{
    SCOPED_TRACE(::testing::Message() << "count=" << imageCount << ", invalid=" << invalidIndex
                                      << ", height=" << invalidHeight << ", short output=" << shortOutput);
    nvcv::test::StreamGuard streamGuard;
    cudaStream_t            stream = streamGuard.get();
    Require(stream != nullptr, "stream create failed");
    nvcv::ImageBatchVarShape input(std::max(imageCount, 1));
    nvcv::ImageBatchVarShape output(std::max(imageCount, 1));
    std::vector<nvcv::Image> images;
    std::vector<nvcv::Image> outputs;
    for (int index = 0; index < imageCount; ++index)
    {
        const bool invalid = index == invalidIndex;
        images.emplace_back(nvcv::Size2D{invalid && !invalidHeight ? 1 : 16, invalid && invalidHeight ? 1 : 16},
                            nvcv::FMT_U8);
        input.pushBack(images.back());
        outputs.emplace_back(nvcv::Size2D{8, 8}, nvcv::FMT_U8);
        if (!shortOutput || index + 1 < imageCount)
            output.pushBack(outputs.back());
        auto inputData  = images.back().exportData<nvcv::ImageDataStridedCuda>();
        auto outputData = outputs.back().exportData<nvcv::ImageDataStridedCuda>();
        Require(cudaMemset2DAsync(inputData->plane(0).basePtr, inputData->plane(0).rowStride, 0,
                                  inputData->plane(0).width, inputData->plane(0).height, stream)
                    == cudaSuccess,
                "input fill failed");
        Require(cudaMemset2DAsync(outputData->plane(0).basePtr, outputData->plane(0).rowStride, 0xA5, 8, 8, stream)
                    == cudaSuccess,
                "output sentinel fill failed");
    }
    Require(cudaStreamSynchronize(stream) == cudaSuccess, "setup sync failed");
    std::vector<int> originalReferences;
    std::vector<int> originalOutputReferences;
    for (const auto &image : images) originalReferences.push_back(RefCount(image));
    for (const auto &image : outputs) originalOutputReferences.push_back(RefCount(image));

    cvcuda::Resize resize;
    auto          &state = RecordingState::Get();
    state.ranges.clear();
    state.exports              = 0;
    state.validationRangeCount = -1;
    state.recording            = true;
    const auto status
        = cvcudaResizeVarShapeSubmit(resize.handle(), stream, input.handle(), output.handle(), NVCV_INTERP_LINEAR);
    state.recording = false;
    std::string message(1024, '\0');
    nvcvGetLastErrorMessage(message.data(), static_cast<int32_t>(message.size()));
    message.resize(message.find('\0'));
    if (invalidIndex >= 0)
        CheckInvalidValidation(state, status, message, imageCount, invalidIndex, expectPrefix);
    else if (imageCount > 0)
        CheckValidValidation(state, status, stream, imageCount, expectPrefix);
    else
    {
        Require(state.ranges.empty(), "empty input fetched image handles");
        Require(status == NVCV_ERROR_INVALID_ARGUMENT, "empty batch error status changed");
        Require(message == "Images in the input batch must all have the same format",
                "empty batch error message changed");
    }
    for (size_t index = 0; index < images.size(); ++index)
        Require(RefCount(images[index]) == originalReferences[index], "source handle leaked");
    CheckOutputs(outputs, originalOutputReferences, invalidIndex);
}

void RunInvalidVariations(int imageCount, int invalidIndex, bool expectPrefix)
{
    for (bool invalidHeight : {false, true})
        for (bool shortOutput : {false, true})
            RunCase(imageCount, invalidIndex, invalidHeight, shortOutput, expectPrefix);
}

void RunRegressionMatrix(bool expectPrefix)
{
    RunCase(0, -1, false, false, expectPrefix);
    for (int imageCount : {1, 2, 31, 32, 33, 63, 64, 65, 97, 256})
    {
        RunCase(imageCount, -1, false, false, expectPrefix);
        const std::set<int> invalidIndices = {0, 1, 30, 31, 32, 33, 63, 64, imageCount - 1};
        for (int invalidIndex : invalidIndices)
        {
            if (invalidIndex < 0 || invalidIndex >= imageCount)
                continue;
            RunInvalidVariations(imageCount, invalidIndex, expectPrefix);
        }
    }
}

} // namespace

extern "C" NVCVStatus nvcvImageBatchVarShapeGetImages(NVCVImageBatchHandle batch, int32_t begin,
                                                      NVCVImageHandle *handles, int32_t count)
{
    using Function       = NVCVStatus (*)(NVCVImageBatchHandle, int32_t, NVCVImageHandle *, int32_t);
    static auto function = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "nvcvImageBatchVarShapeGetImages"));
    if (function == nullptr)
        std::abort();
    if (auto &state = RecordingState::Get(); state.recording)
        state.ranges.push_back({begin, count});
    return function(batch, begin, handles, count);
}

extern "C" NVCVStatus nvcvImageBatchExportData(NVCVImageBatchHandle batch, CUstream stream, NVCVImageBatchData *data)
{
    using Function       = NVCVStatus (*)(NVCVImageBatchHandle, CUstream, NVCVImageBatchData *);
    static auto function = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "nvcvImageBatchExportData"));
    if (function == nullptr)
        std::abort();
    if (auto &state = RecordingState::Get(); state.recording)
    {
        if (state.validationRangeCount < 0)
            state.validationRangeCount = static_cast<int>(state.ranges.size());
        ++state.exports;
    }
    return function(batch, stream, data);
}

TEST(ResizePrefix, preserves_linear_error_and_handle_behavior)
{
    EXPECT_NO_THROW(RunRegressionMatrix(false));
}

TEST(ResizePrefix, retains_only_first_handle_then_contiguous_suffix)
{
    EXPECT_NO_THROW(RunRegressionMatrix(true));
}

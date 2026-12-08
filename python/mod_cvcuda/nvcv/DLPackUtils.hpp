/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef NVCV_PYTHON_PRIV_DLPACKUTILS_HPP
#define NVCV_PYTHON_PRIV_DLPACKUTILS_HPP

#include <common/Binding.hpp>
#include <dlpack/dlpack.h>
#include <nvcv/ArrayData.hpp>
#include <nvcv/TensorData.hpp>

namespace nvcvpy::priv {

namespace py = nanobind;

class DLPackTensor final
{
public:
    DLPackTensor() noexcept;
    explicit DLPackTensor(const DLTensor &tensor);
    explicit DLPackTensor(DLManagedTensor &&tensor);
    explicit DLPackTensor(const py::buffer_info &info, const DLDevice &dev);
    explicit DLPackTensor(const nvcv::TensorDataStrided &tensorData);
    explicit DLPackTensor(const nvcv::ArrayData &arrayData);

    DLPackTensor(DLPackTensor &&that) noexcept;
    ~DLPackTensor();

    DLPackTensor &operator=(DLPackTensor &&that) noexcept;

    const DLTensor *operator->() const;
    DLTensor       *operator->();

    const DLTensor &operator*() const;
    DLTensor       &operator*();

private:
    DLManagedTensor m_tensor;
};

nvcv::DataType ToNVCVDataType(const DLDataType &dtype);
DLDataType     ToDLDataType(const nvcv::DataType &dataType);
DLDataType     ToDLDataType(nvcv::DataKind kind, int bits, int lanes);
bool           IsCudaAccessible(DLDeviceType devType);

// PyTorch and CuPy built for ROCm tag their GPU tensors kDLROCM.
#ifdef USE_HIP
inline constexpr DLDeviceType kDLGpuDevice = kDLROCM;
#else
inline constexpr DLDeviceType kDLGpuDevice = kDLCUDA;
#endif

} // namespace nvcvpy::priv

#endif // NVCV_PYTHON_PRIV_DLPACKUTILS_HPP

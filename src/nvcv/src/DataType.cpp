/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "priv/DataType.hpp"

#include "priv/Exception.hpp"
#include "priv/Status.hpp"
#include "priv/SymbolVersioning.hpp"
#include "priv/TLS.hpp"

#include <nvcv/DataType.h>
#include <nvcv/util/Assert.h>
#include <nvcv/util/String.hpp>

#include <algorithm>
#include <cstring>

namespace priv = nvcv::priv;
namespace util = nvcv::util;

NVCV_DEFINE_API(0, 0, NVCVStatus, nvcvMakeDataType,
                (NVCVDataType * outDataType, NVCVDataKind dataKind, NVCVPacking packing))
{
    return priv::ProtectCall(
        [&outDataType, &dataKind, &packing]
        {
            if (outDataType == nullptr)
            {
                throw priv::Exception(NVCV_ERROR_INVALID_ARGUMENT, "Pointer to output data type cannot be NULL");
            }

            priv::DataType type{dataKind, packing};
            if (dataKind == NVCV_DATA_KIND_BFLOAT)
            {
                for (int bits : type.bpc())
                    if (bits != 0 && bits != 16)
                        throw priv::Exception(NVCV_ERROR_INVALID_ARGUMENT, "BFLOAT channels must contain 16 bits");
            }
            *outDataType = type.value();
        });
}

NVCV_DEFINE_API(0, 0, NVCVStatus, nvcvDataTypeGetPacking, (NVCVDataType type, NVCVPacking *outPacking))
{
    return priv::ProtectCall(
        [&outPacking, &type]
        {
            if (outPacking == nullptr)
            {
                throw priv::Exception(NVCV_ERROR_INVALID_ARGUMENT, "Pointer to output packing cannot be NULL");
            }

            priv::DataType ptype{type};
            *outPacking = ptype.packing();
        });
}

NVCV_DEFINE_API(0, 0, NVCVStatus, nvcvDataTypeGetBitsPerPixel, (NVCVDataType type, int32_t *outBPP))
{
    return priv::ProtectCall(
        [&outBPP, &type]
        {
            if (outBPP == nullptr)
            {
                throw priv::Exception(NVCV_ERROR_INVALID_ARGUMENT, "Pointer to bits per pixel output cannot be NULL");
            }

            priv::DataType ptype{type};
            *outBPP = ptype.bpp();
        });
}

NVCV_DEFINE_API(0, 0, NVCVStatus, nvcvDataTypeGetBitsPerChannel, (NVCVDataType type, int32_t *outBits))
{
    return priv::ProtectCall(
        [&outBits, &type]
        {
            if (outBits == nullptr)
            {
                throw priv::Exception(NVCV_ERROR_INVALID_ARGUMENT, "Pointer to bits per channel output cannot be NULL");
            }

            priv::DataType         ptype{type};
            std::array<int32_t, 4> tmp = ptype.bpc();
            static_assert(sizeof(tmp) == 4 * sizeof(*outBits));
            std::copy(tmp.begin(), tmp.end(), outBits); // no UB!
        });
}

NVCV_DEFINE_API(0, 0, NVCVStatus, nvcvDataTypeGetDataKind, (NVCVDataType type, NVCVDataKind *outDataKind))
{
    return priv::ProtectCall(
        [&outDataKind, &type]
        {
            if (outDataKind == nullptr)
            {
                throw priv::Exception(NVCV_ERROR_INVALID_ARGUMENT, "Pointer to data type output cannot be NULL");
            }

            priv::DataType ptype{type};
            *outDataKind = ptype.dataKind();
        });
}

NVCV_DEFINE_API(0, 0, NVCVStatus, nvcvDataTypeGetNumChannels, (NVCVDataType type, int32_t *outNumChannels))
{
    return priv::ProtectCall(
        [&outNumChannels, &type]
        {
            if (outNumChannels == nullptr)
            {
                throw priv::Exception(NVCV_ERROR_INVALID_ARGUMENT,
                                      "Pointer to number of channels output cannot be NULL");
            }

            priv::DataType ptype{type};
            *outNumChannels = ptype.numChannels();
        });
}

NVCV_DEFINE_API(0, 0, NVCVStatus, nvcvDataTypeGetChannelType,
                (NVCVDataType type, int32_t channel, NVCVDataType *outChannelType))
{
    return priv::ProtectCall(
        [&outChannelType, &type, &channel]
        {
            if (outChannelType == nullptr)
            {
                throw priv::Exception(NVCV_ERROR_INVALID_ARGUMENT, "Pointer to channel type output cannot be NULL");
            }

            priv::DataType ptype{type};
            *outChannelType = ptype.channelType(channel).value();
        });
}

NVCV_DEFINE_API(0, 0, const char *, nvcvDataTypeGetName, (NVCVDataType type))
{
    priv::CoreTLS &tls = priv::GetCoreTLS(); // noexcept

    char *buffer  = tls.bufDataTypeName.data();
    auto  bufSize = static_cast<int>(tls.bufDataTypeName.size());

    try
    {
        util::BufferOStream(buffer, bufSize) << priv::DataType{type};

        using namespace std::literals;

        util::ReplaceAllInline(buffer, bufSize, "NVCV_DATA_KIND_", "");
        util::ReplaceAllInline(buffer, bufSize, "NVCV_PACKING_", "");
    }
    catch (std::exception &e)
    {
        std::snprintf(buffer, bufSize, "%s", e.what());
    }
    catch (...)
    {
        std::snprintf(buffer, bufSize, "Unexpected error retrieving NVCVDataType string representation");
    }

    return buffer;
}

NVCV_DEFINE_API(0, 0, NVCVStatus, nvcvDataTypeGetStrideBytes, (NVCVDataType type, int32_t *dtypeStride))
{
    return priv::ProtectCall(
        [&dtypeStride, &type]
        {
            if (dtypeStride == nullptr)
            {
                throw priv::Exception(NVCV_ERROR_INVALID_ARGUMENT, "Pointer to data type stride output cannot be NULL");
            }

            priv::DataType ptype{type};
            *dtypeStride = ptype.strideBytes();
        });
}

NVCV_DEFINE_API(0, 2, NVCVStatus, nvcvDataTypeGetAlignment, (NVCVDataType type, int32_t *outAlignment))
{
    return priv::ProtectCall(
        [&outAlignment, &type]
        {
            if (outAlignment == nullptr)
            {
                throw priv::Exception(NVCV_ERROR_INVALID_ARGUMENT, "Pointer to alignment cannot be NULL");
            }

            priv::DataType ptype{type};
            *outAlignment = ptype.alignment();
        });
}

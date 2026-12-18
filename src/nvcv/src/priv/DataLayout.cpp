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

#include "DataLayout.hpp"

#include "Bitfield.hpp"
#include "Exception.hpp"
#include "TLS.hpp"

#include <nvcv/util/Assert.h>
#include <nvcv/util/Math.hpp>
#include <nvcv/util/String.hpp>

#include <array>
#include <iostream>

//                    |63 62 61|60 59 58|57 56 55|54|53 52 51|50 49 48|47|46 45 44|43 42 41 40|39 38|37 36 35|
//                    |DataKind|  BPP3  |  BPP2  +C2+ Pack2  |  BPP1  +C1+ Pack1  |    BPP0   +Chan0+  Pack0 |
//                                            |DataKind|  BPP   |    CX  | CHType |
//                                            |      Additional channel info      |
//
//  |34 33 32 31 30 29 28 27 26 25 24 23 22 21 20|19 18 17|16|15|14 13 12|11 10 09|08 07 06|05 04 03|02 01 00|
//  |14|13 12|11 10|09 08 07|06 05 04 03|02 01 00|
//  |RG+CLocV+CLocH+YCbCrEnc+ XferFunc  + CSpace |  CSS   | 0|  | MemLay |    unused |C |AT|     Swizzle     |
//  |RG+CLocV+CLocH+        + XferFunc  + CSpace |RGB,HSV,| 1|
//  |                       |   Raw Pattern   | 0| 1  1  1| 1|
//  |                       | XYZ,LAB,LUV,... | 1| 1  1  1| 1|
//  | 1  1  1  1  1  1  1  UNDEFINED   1  1  1  1  1  1  1  1|

namespace nvcv::priv {

namespace {

struct PackingData
{
    const char       *name;
    NVCVPackingParams params;
};

bool operator<(const PackingData &a, const PackingData &b)
{
    // Not comparing alignment on purpose. User might not know it.
    if (a.params.swizzle == b.params.swizzle)
    {
        for (int i = 0; i < 4; ++i)
        {
            if (a.params.bits[i] != b.params.bits[i])
            {
                return a.params.bits[i] < b.params.bits[i];
            }
        }
        return false;
    }
    else
    {
        return a.params.swizzle < b.params.swizzle;
    }
}

#define STRINGIZE(x) #x

const std::map<NVCVPacking, PackingData> g_packingToData = {
#define DEF_PACK1(x)                                                                   \
    {                                                                                  \
        NVCV_PACKING_X##x,                                                             \
        {                                                                              \
            STRINGIZE(NVCV_PACKING_X##x),                                              \
            {                                                                          \
                NVCV_ORDER_LSB, util::RoundUpNextPowerOfTwo(x / 8), NVCV_SWIZZLE_0000, \
                {                                                                      \
                    x                                                                  \
                }                                                                      \
            }                                                                          \
        }                                                                              \
    }

#define DEF_PACK2(x, y)                                                                      \
    {                                                                                        \
        NVCV_PACKING_X##x##Y##y,                                                             \
        {                                                                                    \
            STRINGIZE(NVCV_PACKING_X##x##Y##y),                                              \
            {                                                                                \
                NVCV_ORDER_LSB, util::RoundUpNextPowerOfTwo((x + y) / 8), NVCV_SWIZZLE_0000, \
                {                                                                            \
                    x, y                                                                     \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
    }

#define DEF_PACK3(x, y, z)                                                                       \
    {                                                                                            \
        NVCV_PACKING_X##x##Y##y##Z##z,                                                           \
        {                                                                                        \
            STRINGIZE(NVCV_PACKING_X##x##Y##y##Z##z),                                            \
            {                                                                                    \
                NVCV_ORDER_LSB, util::RoundUpNextPowerOfTwo((x + y + z) / 8), NVCV_SWIZZLE_0000, \
                {                                                                                \
                    x, y, z                                                                      \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }

#define DEF_PACK4(x, y, z, w)                                                                        \
    {                                                                                                \
        NVCV_PACKING_X##x##Y##y##Z##z##W##w,                                                         \
        {                                                                                            \
            STRINGIZE(NVCV_PACKING_X##x##Y##y##Z##z##W##w),                                          \
            {                                                                                        \
                NVCV_ORDER_LSB, util::RoundUpNextPowerOfTwo((x + y + z + w) / 8), NVCV_SWIZZLE_0000, \
                {                                                                                    \
                    x, y, z, w                                                                       \
                }                                                                                    \
            }                                                                                        \
        }                                                                                            \
    }

#define DEF_FIX_PACK2(x, y)                                                                                       \
    {                                                                                                             \
        NVCV_PACKING_X##x##_Y##y,                                                                                 \
        {                                                                                                         \
            STRINGIZE(NVCV_PACKING_X##x##_Y##y),                                                                  \
            {                                                                                                     \
                NVCV_ORDER_MSB, util::RoundUpNextPowerOfTwo((x == y) ? (x / 8) : (x + y) / 8), NVCV_SWIZZLE_0000, \
                {                                                                                                 \
                    x, y                                                                                          \
                }                                                                                                 \
            }                                                                                                     \
        }                                                                                                         \
    }
#define DEF_FIX_PACK3(x, y, z)                                                                               \
    {                                                                                                        \
        NVCV_PACKING_X##x##_Y##y##_Z##z,                                                                     \
        {                                                                                                    \
            STRINGIZE(NVCV_PACKING_X##x##_Y##y##_Z##z),                                                      \
            {                                                                                                \
                NVCV_ORDER_MSB, util::RoundUpNextPowerOfTwo((x == y && y == z) ? (x / 8) : (x + y + z) / 8), \
                    NVCV_SWIZZLE_0000,                                                                       \
                {                                                                                            \
                    x, y, z                                                                                  \
                }                                                                                            \
            }                                                                                                \
        }                                                                                                    \
    }

#define DEF_FIX_PACK4(x, y, z, w)                                                                              \
    {                                                                                                          \
        NVCV_PACKING_X##x##_Y##y##_Z##z##_W##w,                                                                \
        {                                                                                                      \
            STRINGIZE(NVCV_PACKING_X##x##_Y##y##_Z##z##_W##w),                                                 \
            {                                                                                                  \
                NVCV_ORDER_MSB,                                                                                \
                    util::RoundUpNextPowerOfTwo((x == y && y == z && z == w) ? (x / 8) : (x + y + z + w) / 8), \
                    NVCV_SWIZZLE_0000,                                                                         \
                {                                                                                              \
                    x, y, z, w                                                                                 \
                }                                                                                              \
            }                                                                                                  \
        }                                                                                                      \
    }

#define DEF_MSB_PACK1(x, bx)                                                                  \
    {                                                                                         \
        NVCV_PACKING_X##x##b##bx,                                                             \
        {                                                                                     \
            STRINGIZE(NVCV_PACKING_X##x##b##bx),                                              \
            {                                                                                 \
                NVCV_ORDER_MSB, util::RoundUpNextPowerOfTwo((x + bx) / 8), NVCV_SWIZZLE_X000, \
                {                                                                             \
                    x, bx                                                                     \
                }                                                                             \
            }                                                                                 \
        }                                                                                     \
    }

#define DEF_LSB_PACK1(bx, x)                                                                  \
    {                                                                                         \
        NVCV_PACKING_b##bx##X##x,                                                             \
        {                                                                                     \
            STRINGIZE(NVCV_PACKING_b##bx##X##x),                                              \
            {                                                                                 \
                NVCV_ORDER_LSB, util::RoundUpNextPowerOfTwo((x + bx) / 8), NVCV_SWIZZLE_Y000, \
                {                                                                             \
                    bx, x                                                                     \
                }                                                                             \
            }                                                                                 \
        }                                                                                     \
    }

#define DEF_FIX_MSB_PACK2(x, bx, y, by)                                                                       \
    {                                                                                                         \
        NVCV_PACKING_X##x##b##bx##_Y##y##b##by,                                                               \
        {                                                                                                     \
            STRINGIZE(NVCV_PACKING_X##x##b##bx##_Y##y##b##by),                                                \
            {                                                                                                 \
                NVCV_ORDER_MSB,                                                                               \
                    util::RoundUpNextPowerOfTwo((x + bx) == (y + by) ? (x + bx) / 8 : (x + bx + y + by) / 8), \
                    NVCV_SWIZZLE_XZ00,                                                                        \
                {                                                                                             \
                    x, bx, y, by                                                                              \
                }                                                                                             \
            }                                                                                                 \
        }                                                                                                     \
    }

#define DEF_FIX_LSB_PACK2(bx, x, by, y)                                                                       \
    {                                                                                                         \
        NVCV_PACKING_b##bx##X##x##_Y##y##b##by,                                                               \
        {                                                                                                     \
            STRINGIZE(NVCV_PACKING_b##bx##X##x##_Y##y##b##by),                                                \
            {                                                                                                 \
                NVCV_ORDER_LSB,                                                                               \
                    util::RoundUpNextPowerOfTwo((x + bx) == (y + by) ? (x + bx) / 8 : (x + bx + y + by) / 8), \
                    NVCV_SWIZZLE_YW00,                                                                        \
                {                                                                                             \
                    bx, x, by, y                                                                              \
                }                                                                                             \
            }                                                                                                 \
        }                                                                                                     \
    }

#define DEF_LSB_PACK3(bx, x, y, z)                                                                    \
    {                                                                                                 \
        NVCV_PACKING_b##bx##X##x##Y##y##Z##z,                                                         \
        {                                                                                             \
            STRINGIZE(NVCV_PACKING_b##bx##X##x##Y##y##Z##z),                                          \
            {                                                                                         \
                NVCV_ORDER_LSB, util::RoundUpNextPowerOfTwo((bx + x + y + z) / 8), NVCV_SWIZZLE_YZW0, \
                {                                                                                     \
                    bx, x, y, z                                                                       \
                }                                                                                     \
            }                                                                                         \
        }                                                                                             \
    }

#define DEF_MSB_PACK3(x, y, z, bz)                                                                    \
    {                                                                                                 \
        NVCV_PACKING_X##x##Y##y##Z##z##b##bz,                                                         \
        {                                                                                             \
            STRINGIZE(NVCV_PACKING_b##bx##X##x##Y##y##Z##z),                                          \
            {                                                                                         \
                NVCV_ORDER_MSB, util::RoundUpNextPowerOfTwo((x + y + z + bz) / 8), NVCV_SWIZZLE_XYZ0, \
                {                                                                                     \
                    x, y, z, bz                                                                       \
                }                                                                                     \
            }                                                                                         \
        }                                                                                             \
    }

#define DEF_LSB_PACK4(x, y, z, w)                                                                    \
    {                                                                                                \
        NVCV_PACKING_X##x##Y##y##Z##z##W##w,                                                         \
        {                                                                                            \
            STRINGIZE(NVCV_PACKING_X##x##Y##y##Z##z##W##w),                                          \
            {                                                                                        \
                NVCV_ORDER_LSB, util::RoundUpNextPowerOfTwo((x + y + z + w) / 8), NVCV_SWIZZLE_0000, \
                {                                                                                    \
                    x, y, z, w                                                                       \
                }                                                                                    \
            }                                                                                        \
        }                                                                                            \
    }

    DEF_PACK1(1),

    DEF_PACK1(2),

    DEF_PACK1(4),

    DEF_PACK1(8),
    DEF_LSB_PACK1(4, 4),
    DEF_MSB_PACK1(4, 4),

    DEF_PACK2(4, 4),
    DEF_PACK3(3, 3, 2),

    DEF_PACK1(16),
    DEF_FIX_PACK2(8, 8),
    DEF_LSB_PACK1(6, 10),
    DEF_MSB_PACK1(10, 6),
    DEF_LSB_PACK1(2, 14),
    DEF_MSB_PACK1(14, 2),
    DEF_MSB_PACK1(12, 4),
    DEF_LSB_PACK1(4, 12),
    DEF_PACK3(5, 5, 6),
    DEF_PACK3(5, 6, 5),
    DEF_PACK3(6, 5, 5),
    DEF_LSB_PACK3(4, 4, 4, 4),
    DEF_LSB_PACK4(4, 4, 4, 4),
    DEF_LSB_PACK3(1, 5, 5, 5),
    DEF_PACK4(1, 5, 5, 5),
    DEF_PACK4(5, 1, 5, 5),
    DEF_PACK4(5, 5, 1, 5),
    DEF_PACK4(5, 5, 5, 1),

    DEF_PACK1(24),
    DEF_FIX_PACK3(8, 8, 8),

    DEF_PACK1(32),
    DEF_FIX_PACK2(16, 16),
    DEF_MSB_PACK1(20, 12),
    DEF_LSB_PACK1(12, 20),
    DEF_MSB_PACK1(24, 8),
    DEF_LSB_PACK1(8, 24),
    DEF_PACK3(10, 11, 11),
    DEF_PACK3(11, 11, 10),
    DEF_PACK4(2, 10, 10, 10),
    DEF_FIX_PACK4(8, 8, 8, 8),
    DEF_FIX_MSB_PACK2(10, 6, 10, 6),
    DEF_PACK4(10, 10, 10, 2),
    DEF_FIX_MSB_PACK2(12, 4, 12, 4),

    DEF_LSB_PACK3(2, 10, 10, 10),
    DEF_MSB_PACK3(10, 10, 10, 2),

    DEF_PACK1(48),
    DEF_FIX_PACK3(16, 16, 16),

    DEF_PACK1(64),
    DEF_FIX_PACK2(32, 32),
    DEF_FIX_PACK4(16, 16, 16, 16),

    DEF_PACK1(96),
    DEF_FIX_PACK3(32, 32, 32),

    DEF_PACK1(128),
    DEF_FIX_PACK2(64, 64),
    DEF_FIX_PACK4(32, 32, 32, 32),

    DEF_PACK1(192),
    DEF_FIX_PACK3(64, 64, 64),

    DEF_PACK1(256),
    DEF_FIX_PACK2(128, 128),
    DEF_FIX_PACK4(64, 64, 64, 64),

// clang-format-14.0.6 segfaults on the lines below. We have to
// declare them as a macro and use them. It segfaults even if we
// mark them with clang-format off
// clang-format off
#define CLANGFORMAT_WAR                                                             \
    {NVCV_PACKING_0,            {"NVCV_PACKING_0",            {NVCV_ORDER_LSB, 0,NVCV_SWIZZLE_0000}}},          \
    {NVCV_PACKING_X8_Y8__X8_Z8, {"NVCV_PACKING_X8_Y8__X8_Z8", {NVCV_ORDER_MSB, 1, NVCV_SWIZZLE_XYXZ, {8, 8, 8, 8}}}}, \
    {NVCV_PACKING_Y8_X8__Z8_X8, {"NVCV_PACKING_Y8_X8__Z8_X8", {NVCV_ORDER_MSB, 1, NVCV_SWIZZLE_YXZX, {8, 8, 8, 8}}}}, \
    {NVCV_PACKING_X5Y5b1Z5,     {"NVCV_PACKING_X5Y5b1Z5",     {NVCV_ORDER_LSB, 2,NVCV_SWIZZLE_XYW0, {5, 5, 1, 5}}}}, \
    {NVCV_PACKING_X32_Y24b8,    {"NVCV_PACKING_X32_Y24b8",     {NVCV_ORDER_MSB,4, NVCV_SWIZZLE_XY00, {32, 24, 8, 0}}}}
    CLANGFORMAT_WAR,
    // clang-format on
};

const std::multimap<PackingData, NVCVPacking> g_dataToPacking = []
{
    std::multimap<PackingData, NVCVPacking> map;

    for (const auto &[packing, data] : g_packingToData)
    {
        map.emplace(data, packing);
    }

    return map;
}();

using PackingLookupIterator = std::multimap<PackingData, NVCVPacking>::const_iterator;

} // namespace

std::optional<NVCVPacking> MakeNVCVPacking(int bitsX, int bitsY, int bitsZ, int bitsW) noexcept
{
    NVCVPackingParams params = {};

    if (bitsY == 0 || bitsZ == 0)
    {
        int origX = bitsX;
        int origY = bitsY;

        // We use MSB representation, e.g. X10b6
        switch (origX)
        {
        case 10:
        case 12:
        case 14:
            bitsY          = 16 - origX;
            params.swizzle = NVCV_SWIZZLE_X000;
            break;
        case 20:
            bitsY          = 32 - origX;
            params.swizzle = NVCV_SWIZZLE_X000;
            break;
        default:
            break;
        }

        switch (origY)
        {
        case 10:
        case 12:
        case 14:
            bitsZ          = 16 - origY;
            params.swizzle = NVCV_SWIZZLE_XZ00;
            break;
        case 20:
            bitsZ          = 32 - origY;
            params.swizzle = NVCV_SWIZZLE_XZ00;
            break;
        default:
            break;
        }
    }

    params.bits[0] = bitsX;
    params.bits[1] = bitsY;
    params.bits[2] = bitsZ;
    params.bits[3] = bitsW;

    return MakeNVCVPacking(params);
}

static NVCVSwizzle MakeNVCVSwizzleFromBits(const int (&bits)[4])
{
    std::array<NVCVChannel, 4> swc;
    for (int i = 0; i < 4; ++i)
    {
        swc[i] = bits[i] != 0 ? (NVCVChannel)(i + NVCV_CHANNEL_X) : NVCV_CHANNEL_0;
    }
    return MakeNVCVSwizzle(swc[0], swc[1], swc[2], swc[3]);
}

static PackingLookupIterator FindSmallestAlignment(PackingLookupIterator itbegin, PackingLookupIterator itend) noexcept
{
    auto it = itbegin;
    for (; itbegin != itend; ++itbegin) // NOSONAR: iterator search must return the matching candidate.
    {
        if (itbegin->first.params.alignment < it->first.params.alignment)
        {
            it = itbegin;
        }
    }
    return it;
}

static PackingLookupIterator FindCompatibleAlignment(PackingLookupIterator itbegin,
                                                     PackingLookupIterator itend) noexcept
{
    auto it = itbegin;
    for (; itbegin != itend; ++itbegin) // NOSONAR: the loop must return the matching candidate iterator.
    {
        // Smaller alignments are valid.
        if (it->first.params.alignment >= itbegin->first.params.alignment)
        {
            return itbegin;
        }
    }
    return itend;
}

static PackingLookupIterator FindPackingForAlignment(PackingLookupIterator itbegin, PackingLookupIterator itend,
                                                     int alignment) noexcept
{
    if (alignment == 0)
    {
        return FindSmallestAlignment(itbegin, itend);
    }
    return FindCompatibleAlignment(itbegin, itend);
}

static bool MatchesByteOrder(const NVCVPackingParams &params, const PackingData &candidate) noexcept
{
    return GetNumChannels(params.swizzle) < 2 || candidate.params.byteOrder == params.byteOrder;
}

static bool MatchesSwizzle(const NVCVPackingParams &params, const PackingData &candidate)
{
    if (params.swizzle == NVCV_SWIZZLE_0000)
    {
        return true;
    }

    NVCVSwizzle sw = candidate.params.swizzle;
    if (sw == NVCV_SWIZZLE_0000)
    {
        sw = MakeNVCVSwizzleFromBits(params.bits);
    }

    return sw == params.swizzle;
}

std::optional<NVCVPacking> MakeNVCVPacking(const NVCVPackingParams &params) noexcept
{
    PackingData key = {};
    key.params      = params;

    // Normalize swizzle
    if (key.params.swizzle != NVCV_SWIZZLE_XYXZ && key.params.swizzle != NVCV_SWIZZLE_YXZX && !IsSubWord(key.params))
    {
        key.params.swizzle = NVCV_SWIZZLE_0000;
    }

    auto [itbegin, itend] = g_dataToPacking.equal_range(key);
    if (itbegin == itend)
    {
        return std::nullopt;
    }

    auto it = FindPackingForAlignment(itbegin, itend, params.alignment);
    if (it == itend || !MatchesByteOrder(params, it->first) || !MatchesSwizzle(params, it->first))
    {
        return std::nullopt;
    }

    return it->second;
}

const std::array<uint64_t, NVCV_MAX_SWIZZLE_COUNT> swizzleBitsArray
    = {NVCV_DETAIL_MAKE_SWZL(0, 0, 0, 0), NVCV_DETAIL_MAKE_SWZL(X, 0, 0, 0), NVCV_DETAIL_MAKE_SWZL(X, Y, 0, 0),
       NVCV_DETAIL_MAKE_SWZL(X, Y, Z, 0), NVCV_DETAIL_MAKE_SWZL(X, Y, Z, W), NVCV_DETAIL_MAKE_SWZL(1, 0, 0, 0),
       NVCV_DETAIL_MAKE_SWZL(0, 0, 0, 1), NVCV_DETAIL_MAKE_SWZL(Z, Y, X, W), NVCV_DETAIL_MAKE_SWZL(W, X, Y, Z),
       NVCV_DETAIL_MAKE_SWZL(W, Z, Y, X), NVCV_DETAIL_MAKE_SWZL(Y, Z, W, X), NVCV_DETAIL_MAKE_SWZL(X, Y, Z, 1),
       NVCV_DETAIL_MAKE_SWZL(Y, Z, W, 1), NVCV_DETAIL_MAKE_SWZL(X, X, X, 1), NVCV_DETAIL_MAKE_SWZL(X, Z, Y, 1),
       NVCV_DETAIL_MAKE_SWZL(Z, Y, X, 1), NVCV_DETAIL_MAKE_SWZL(Z, Y, X, 0), NVCV_DETAIL_MAKE_SWZL(W, Z, Y, 1),
       NVCV_DETAIL_MAKE_SWZL(0, X, 0, 0), NVCV_DETAIL_MAKE_SWZL(0, 0, X, 0), NVCV_DETAIL_MAKE_SWZL(0, 0, 0, X),
       NVCV_DETAIL_MAKE_SWZL(Y, 0, 0, 0), NVCV_DETAIL_MAKE_SWZL(0, Y, 0, 0), NVCV_DETAIL_MAKE_SWZL(0, 0, Y, 0),
       NVCV_DETAIL_MAKE_SWZL(0, 0, 0, Y), NVCV_DETAIL_MAKE_SWZL(0, X, Y, 0), NVCV_DETAIL_MAKE_SWZL(X, X, X, Y),
       NVCV_DETAIL_MAKE_SWZL(Y, Y, Y, X), NVCV_DETAIL_MAKE_SWZL(0, Y, X, 0), NVCV_DETAIL_MAKE_SWZL(X, 0, 0, Y),
       NVCV_DETAIL_MAKE_SWZL(Y, 0, 0, X), NVCV_DETAIL_MAKE_SWZL(X, 0, 0, 1), NVCV_DETAIL_MAKE_SWZL(X, Y, 0, 1),
       NVCV_DETAIL_MAKE_SWZL(0, X, Z, 0), NVCV_DETAIL_MAKE_SWZL(0, Z, X, 0), NVCV_DETAIL_MAKE_SWZL(X, Z, Y, 0),
       NVCV_DETAIL_MAKE_SWZL(Y, Z, X, 1), NVCV_DETAIL_MAKE_SWZL(Z, Y, W, 1), NVCV_DETAIL_MAKE_SWZL(0, Y, X, 1),
       NVCV_DETAIL_MAKE_SWZL(X, Y, X, Z), NVCV_DETAIL_MAKE_SWZL(Y, X, Z, X), NVCV_DETAIL_MAKE_SWZL(X, Z, 0, 0),
       NVCV_DETAIL_MAKE_SWZL(W, Y, X, Z), NVCV_DETAIL_MAKE_SWZL(Y, X, 0, 0), NVCV_DETAIL_MAKE_SWZL(Y, X, 0, 1),
       NVCV_DETAIL_MAKE_SWZL(0, 0, Y, X), NVCV_DETAIL_MAKE_SWZL(0, 0, X, Y), NVCV_DETAIL_MAKE_SWZL(0, X, Y, 1),
       NVCV_DETAIL_MAKE_SWZL(0, X, 0, 1), NVCV_DETAIL_MAKE_SWZL(Y, Z, X, W), NVCV_DETAIL_MAKE_SWZL(Y, W, 0, 0),
       NVCV_DETAIL_MAKE_SWZL(X, Y, W, 0), NVCV_DETAIL_MAKE_SWZL(Y, Z, W, 0), NVCV_DETAIL_MAKE_SWZL(Y, Z, 0, 0),
       NVCV_DETAIL_MAKE_SWZL(0, 0, X, 1), NVCV_DETAIL_MAKE_SWZL(0, Z, X, Y)};

NVCVSwizzle MakeNVCVSwizzle(NVCVChannel x, NVCVChannel y, NVCVChannel z, NVCVChannel w) noexcept
{
    NVCVSwizzle swizzle     = NVCV_SWIZZLE_UNSUPPORTED;
    uint64_t    swizzleBits = NVCV_DETAIL_MAKE_SWIZZLE(x, y, z, w);
    for (int i = 0; i < NVCV_MAX_SWIZZLE_COUNT; i++)
    {
        if (swizzleBitsArray[i] == swizzleBits)
        {
            return (NVCVSwizzle)i;
        }
    }
    return swizzle;
}

bool IsSubWord(const NVCVPackingParams &p)
{
    switch (p.swizzle)
    {
    case NVCV_SWIZZLE_0000:
    case NVCV_SWIZZLE_XYXZ:
    case NVCV_SWIZZLE_YXZX:
        return false;
    default:
        break;
    }

    int chbits = 0;
    for (int bits : p.bits)
    {
        if (bits != 0)
        {
            chbits += 1;
        }
    }

    return GetNumChannels(p.swizzle) != chbits;
}

NVCVPackingParams GetPackingParams(NVCVPacking packing) noexcept
{
    auto it = g_packingToData.find(packing);
    NVCV_ASSERT(it != g_packingToData.end());

    NVCVPackingParams params = it->second.params;
    if (params.swizzle == NVCV_SWIZZLE_0000)
    {
        params.swizzle = MakeNVCVSwizzleFromBits(params.bits);
    }

    return params;
}

int GetBitsPerPixel(NVCVPacking packing) noexcept
{
    int bpp = packing >> 6;

    // If bpp <= 8, we store it in the packing. This limits
    // the number of packings there can be (LSB bits), but this number is
    // naturally limited.
    if (bpp == 0)
    {
        int code = packing & 0b1111;

        if (code == 0)
        {
            NVCV_ASSERT(bpp == 0);
            NVCV_ASSERT(packing == NVCV_PACKING_0);
        }
        else if (code <= 2)
        {
            bpp = code;
        }
        else if (code == 3)
        {
            bpp = 4;
        }
        else if (code <= 0b111)
        {
            bpp = 8;
        }
        else
        {
            // invalid
            return 0;
        }
    }
    else
    {
        // Now we decode like this:
        // 1 -> 16 bpp
        // 2 -> 24 bpp
        // 3 -> 32 bpp
        //
        // 4 -> 48 bpp
        // 5 -> 64 bpp
        //
        // 6 -> 96 bpp
        // 7 -> 128 bpp
        //
        // 8 -> 192 bpp
        // 9 -> 256 bpp

        if (bpp <= 3)
        {
            bpp = (bpp + 1) * 8;
        }
        else if (bpp <= 5)
        {
            bpp = (bpp - 1) * 16;
        }
        else if (bpp <= 7)
        {
            bpp = (bpp - 3) * 32;
        }
        else if (bpp <= 9)
        {
            bpp = (bpp - 5) * 64;
        }
        else
        {
            // No valid bit-depth encoding uses this value.
            return 0;
        }
    }

    return bpp;
}

NVCVChannel GetSwizzleChannel(NVCVSwizzle swizzle, int idx) noexcept
{
    // initialize with max in case swizzle is not supported
    uint64_t swizzleBits = UINT64_MAX;
    if (static_cast<unsigned>(swizzle) < swizzleBitsArray.size())
    {
        swizzleBits = swizzleBitsArray[swizzle];
    }
    return (NVCVChannel)ExtractBitfield(swizzleBits, idx * 3, 3);
}

std::array<NVCVChannel, 4> GetChannels(NVCVSwizzle swizzle) noexcept
{
    std::array<NVCVChannel, 4> channels;

    for (int i = 0; i < 4; ++i)
    {
        channels[i] = GetSwizzleChannel(swizzle, i);
    }

    return channels;
}

int GetNumChannels(NVCVSwizzle swizzle) noexcept
{
    std::array<NVCVChannel, 4> channels = GetChannels(swizzle);

    std::array<int, 4> hist = {};

    int count = 0;
    for (int i = 0; i < 4; ++i)
    {
        // only X,Y,Z,W count as channel
        if (NVCV_CHANNEL_X <= channels[i] && channels[i] <= NVCV_CHANNEL_W)
        {
            int idx = channels[i] - NVCV_CHANNEL_X;

            // coverity[underrun-local]
            if (hist[idx] == 0)
            {
                ++count;
            }
            // coverity[underrun-local]
            hist[idx] += 1;
        }
    }

    return count;
}

int GetBlockHeightLog2(NVCVMemLayout memLayout) noexcept
{
    NVCV_ASSERT(NVCV_MEM_LAYOUT_BLOCK1_LINEAR <= memLayout && memLayout <= NVCV_MEM_LAYOUT_BLOCK32_LINEAR);
    return memLayout - NVCV_MEM_LAYOUT_BLOCK1_LINEAR;
}

int GetNumComponents(NVCVPacking packing) noexcept
{
    if (packing == NVCV_PACKING_0)
    {
        return 0;
    }
    else
    {
        return static_cast<int>(ExtractBitfield(packing, 4, 2) + 1);
    }
}

int GetNumChannels(NVCVPacking packing) noexcept
{
    int cnt = GetNumComponents(packing);

    switch (packing)
    {
    case NVCV_PACKING_X8_Y8__X8_Z8:
    case NVCV_PACKING_Y8_X8__Z8_X8:
        NVCV_ASSERT(cnt == 4);
        cnt = 3;
        break;
    default:
        break;
    }
    return cnt;
}

std::array<int32_t, 4> GetBitsPerComponent(NVCVPacking packing) noexcept
{
    std::array<int32_t, 4> bits = {}; // Initialize all elements to 0

    NVCVPackingParams p = GetPackingParams(packing);

    int ncomp = GetNumComponents(packing);

    std::array<NVCVChannel, 4> channels = GetChannels(p.swizzle);

    for (int i = 0; i < ncomp; ++i)
    {
        // Validate array index to prevent buffer overrun
        // Only NVCV_CHANNEL_X through NVCV_CHANNEL_W are valid for indexing p.bits
        if (channels[i] >= NVCV_CHANNEL_X && channels[i] <= NVCV_CHANNEL_W)
        {
            // coverity[underrun-local]
            bits[i] = p.bits[channels[i] - NVCV_CHANNEL_X];
        }
        // For NVCV_CHANNEL_0, NVCV_CHANNEL_1, or invalid channels, bits[i] remains 0
    }

    return bits;
}

int GetAlignment(NVCVPacking packing) noexcept
{
    return GetPackingParams(packing).alignment;
}

static NVCVChannel MaxSwizzleChannel(NVCVSwizzle swizzle) noexcept
{
    NVCVChannel maxSwChannel = NVCV_CHANNEL_0;
    for (int j = 0; j < 4; ++j)
    {
        NVCVChannel swch = GetSwizzleChannel(swizzle, j);
        if (NVCV_CHANNEL_X <= swch && swch <= NVCV_CHANNEL_W)
        {
            maxSwChannel = std::max(maxSwChannel, swch);
        }
    }
    return maxSwChannel;
}

static NVCVChannel NextAlphaChannel(NVCVChannel maxSwChannel)
{
    auto ch = static_cast<NVCVChannel>(maxSwChannel + 1);
    if (ch >= NVCV_CHANNEL_1)
    {
        throw Exception(NVCV_ERROR_INVALID_ARGUMENT,
                        "When swizzle has W channel, it must not have channel with maximum value (channel '1')");
    }
    return ch;
}

static void FillReverseSwizzle(std::array<NVCVChannel, 6> &rev, NVCVSwizzle swizzle)
{
    NVCVChannel maxSwChannel = MaxSwizzleChannel(swizzle);

    for (int j = 0; j < 4; ++j)
    {
        NVCVChannel ch = GetSwizzleChannel(swizzle, j);
        if (ch == NVCV_CHANNEL_1)
        {
            rev[NextAlphaChannel(maxSwChannel)] = NVCV_CHANNEL_1;
        }
        else
        {
            rev[ch] = (NVCVChannel)(NVCV_CHANNEL_X + j);
        }
    }
}

NVCVSwizzle MergePlaneSwizzles(NVCVSwizzle sw0, NVCVSwizzle sw1, NVCVSwizzle sw2, NVCVSwizzle sw3)
{
    // just one plane?
    if (sw1 == NVCV_SWIZZLE_0000)
    {
        if (sw2 == NVCV_SWIZZLE_0000 && sw3 == NVCV_SWIZZLE_0000)
        {
            return sw0;
        }
        else
        {
            throw Exception(NVCV_ERROR_INVALID_ARGUMENT,
                            "When specifying only swizzle for plane #0, swizzle for remaining planes must be 0000");
        }
    }

    std::array<NVCVSwizzle, 4> sw = {sw0, sw1, sw2, sw3};

    std::array<NVCVChannel, 4> swResult = {};

    int curch = 0;
    for (int i = 0; i < 4 && sw[i] != NVCV_SWIZZLE_0000; ++i)
    {
        int nchannels = GetNumChannels(sw[i]);

        std::array<NVCVChannel, 6> rev = {};
        FillReverseSwizzle(rev, sw[i]);

        for (int j = 0; j < nchannels; ++j)
        {
            NVCV_ASSERT(curch + j < 4);

            NVCVChannel ch = rev[j + NVCV_CHANNEL_X];

            // assuming that alpha always go to 4th color model channel channel.
            if (ch == NVCV_CHANNEL_1 && j == nchannels - 1)
            {
                swResult[3] = ch;
            }
            else
            {
                swResult[curch + j] = ch;
            }
        }

        curch += nchannels;
    }

    // Fix up for '1' alpha channel. If any plane has a swizzle with '1',
    // the resulting swizzle must have too.
    for (int i = 0; i < 4; ++i)
    {
        if (GetSwizzleChannel(sw[i], 3) == NVCV_CHANNEL_1)
        {
            NVCV_ASSERT(swResult[3] == NVCV_CHANNEL_0);
            swResult[3] = NVCV_CHANNEL_1;
            break;
        }
    }

    return MakeNVCVSwizzle(swResult[0], swResult[1], swResult[2], swResult[3]);
}

NVCVSwizzle FlipByteOrder(NVCVSwizzle swizzle, int off, int len) noexcept
{
    // there's nothing to flip for 0 or 1 channels.
    if (len <= 1)
    {
        return swizzle;
    }

    std::array<NVCVChannel, 4> comp = priv::GetChannels(swizzle);

    NVCV_ASSERT(off >= 0);
    NVCV_ASSERT(off + len <= 4);

    // Flipping byteOrder must occur at memory space, not component space.
    // So first map swizzle to memory space, i.e., sort components in order
    // they will show up in memory, from lowest address to highest.

    std::array<NVCVChannel, 4> mem = {};
    int                        m   = INT32_MAX;
    int                        M   = INT32_MIN;

    for (int i = 0; i < 4; ++i)
    {
        if (i >= off && i < off + len && NVCV_CHANNEL_X <= comp[i] && comp[i] <= NVCV_CHANNEL_W)
        {
            int pos = comp[i] - NVCV_CHANNEL_X;
            m       = std::min(m, pos);
            M       = std::max(M, pos);
            // coverity[underrun-local]
            mem[pos] = (NVCVChannel)(i + NVCV_CHANNEL_X);
        }
    }

    // Now flip in memory space
    std::array<NVCVChannel, 4> flipped = {};
    for (int i = m; i <= M; ++i)
    {
        NVCVChannel ch = mem[m + ((M - m) - (i - m))];
        NVCV_ASSERT(NVCV_CHANNEL_X <= ch && ch <= NVCV_CHANNEL_W);
        flipped[i] = ch;
    }

    // Now map the flipped memory back to component space
    for (int i = 0; i < 4; ++i)
    {
        if (NVCV_CHANNEL_X <= flipped[i] && flipped[i] <= NVCV_CHANNEL_W)
        {
            // coverity[underrun-local]
            comp[flipped[i] - NVCV_CHANNEL_X] = (NVCVChannel)(i + NVCV_CHANNEL_X);
        }
    }

    // assemble the resulting swizzle.
    return MakeNVCVSwizzle(comp[0], comp[1], comp[2], comp[3]);
}

const char *GetName(NVCVDataKind dataKind)
{
    switch (dataKind)
    {
#define ENUM_CASE(X) \
    case X:          \
        return #X
        ENUM_CASE(NVCV_DATA_KIND_UNSPECIFIED);
        ENUM_CASE(NVCV_DATA_KIND_UNSIGNED);
        ENUM_CASE(NVCV_DATA_KIND_SIGNED);
        ENUM_CASE(NVCV_DATA_KIND_FLOAT);
        ENUM_CASE(NVCV_DATA_KIND_COMPLEX);
        ENUM_CASE(NVCV_DATA_KIND_BFLOAT);
#undef ENUM_CASE
    }
    priv::CoreTLS &tls = priv::GetCoreTLS();
    util::BufferOStream(tls.bufDataKindName.data(), static_cast<int>(tls.bufDataKindName.size()))
        << "NVCVDataKind(" << (int)dataKind << ")";
    return tls.bufDataKindName.data();
}

const char *GetName(NVCVMemLayout memLayout)
{
    switch (memLayout)
    {
#define ENUM_CASE(X) \
    case X:          \
        return #X
        ENUM_CASE(NVCV_MEM_LAYOUT_PITCH_LINEAR);
        ENUM_CASE(NVCV_MEM_LAYOUT_BLOCK1_LINEAR);
        ENUM_CASE(NVCV_MEM_LAYOUT_BLOCK2_LINEAR);
        ENUM_CASE(NVCV_MEM_LAYOUT_BLOCK4_LINEAR);
        ENUM_CASE(NVCV_MEM_LAYOUT_BLOCK8_LINEAR);
        ENUM_CASE(NVCV_MEM_LAYOUT_BLOCK16_LINEAR);
        ENUM_CASE(NVCV_MEM_LAYOUT_BLOCK32_LINEAR);
#undef ENUM_CASE
    }

    priv::CoreTLS &tls = priv::GetCoreTLS();
    util::BufferOStream(tls.bufMemLayoutName.data(), static_cast<int>(tls.bufMemLayoutName.size()))
        << "NVCVMemLayout(" << (int)memLayout << ")";
    return tls.bufMemLayoutName.data();
}

const char *GetName(NVCVChannel swizzleChannel)
{
    switch (swizzleChannel)
    {
    case NVCV_CHANNEL_0:
        return "0";
    case NVCV_CHANNEL_X:
        return "X";
    case NVCV_CHANNEL_Y:
        return "Y";
    case NVCV_CHANNEL_Z:
        return "Z";
    case NVCV_CHANNEL_W:
        return "W";
    case NVCV_CHANNEL_1:
        return "1";
    case NVCV_CHANNEL_FORCE8:
        break;
    }

    priv::CoreTLS &tls = priv::GetCoreTLS();
    util::BufferOStream(tls.bufChannelName.data(), static_cast<int>(tls.bufChannelName.size()))
        << "NVCVChannel(" << (int)swizzleChannel << ")";
    return tls.bufChannelName.data();
}

const char *GetName(NVCVAlphaType alphaType)
{
    switch (alphaType)
    {
    case NVCV_ALPHA_ASSOCIATED:
        return "ASSOCIATED";
    case NVCV_ALPHA_UNASSOCIATED:
        return "UNASSOCIATED";
    }

    priv::CoreTLS &tls = priv::GetCoreTLS();
    util::BufferOStream(tls.bufAlphaTypeName.data(), static_cast<int>(tls.bufAlphaTypeName.size()))
        << "NVCVAlphaType(" << (int)alphaType << ")";
    return tls.bufAlphaTypeName.data();
}

const char *GetName(NVCVExtraChannel channelType)
{
    switch (channelType)
    {
    case NVCV_EXTRA_CHANNEL_U:
        return "U";
    case NVCV_EXTRA_CHANNEL_D:
        return "D";
    case NVCV_EXTRA_CHANNEL_POS3D:
        return "POS3D";
    }

    priv::CoreTLS &tls = priv::GetCoreTLS();
    util::BufferOStream(tls.bufExtraChannelTypeName.data(), static_cast<int>(tls.bufExtraChannelTypeName.size()))
        << "NVCVExtraChannel(" << (int)channelType << ")";
    return tls.bufExtraChannelTypeName.data();
}

const char *GetName(NVCVSwizzle swizzle)
{
    std::array<NVCVChannel, 4> channels = priv::GetChannels(swizzle);

    priv::CoreTLS &tls = priv::GetCoreTLS();
    util::BufferOStream(tls.bufSwizzleName.data(), static_cast<int>(tls.bufSwizzleName.size()))
        << channels[0] << channels[1] << channels[2] << channels[3];
    return tls.bufSwizzleName.data();
}

const char *GetName(NVCVByteOrder byteOrder)
{
    switch (byteOrder)
    {
    case NVCV_ORDER_LSB:
        return "LSB";
    case NVCV_ORDER_MSB:
        return "MSB";
    }

    priv::CoreTLS &tls = priv::GetCoreTLS();
    util::BufferOStream(tls.bufByteOrderName.data(), static_cast<int>(tls.bufByteOrderName.size()))
        << "NVCVByteOrder(" << (int)byteOrder << ")";
    return tls.bufByteOrderName.data();
}

const char *GetName(NVCVPacking packing)
{
    auto it = g_packingToData.find(packing);
    if (it != g_packingToData.end())
    {
        return it->second.name;
    }
    else
    {
        priv::CoreTLS &tls = priv::GetCoreTLS();
        util::BufferOStream(tls.bufPackingName.data(), static_cast<int>(tls.bufPackingName.size()))
            << "NVCVPacking(" << (int)packing << ")";
        return tls.bufPackingName.data();
    }
}

} // namespace nvcv::priv

namespace priv = nvcv::priv;

std::ostream &operator<<(std::ostream &out, NVCVDataKind dataKind)
{
    return out << priv::GetName(dataKind);
}

std::ostream &operator<<(std::ostream &out, NVCVMemLayout memLayout)
{
    return out << priv::GetName(memLayout);
}

std::ostream &operator<<(std::ostream &out, NVCVChannel swizzleChannel)
{
    return out << priv::GetName(swizzleChannel);
}

std::ostream &operator<<(std::ostream &out, NVCVSwizzle swizzle)
{
    return out << priv::GetName(swizzle);
}

std::ostream &operator<<(std::ostream &out, NVCVPacking packing)
{
    return out << priv::GetName(packing);
}

std::ostream &operator<<(std::ostream &out, NVCVByteOrder byteOrder)
{
    return out << priv::GetName(byteOrder);
}

std::ostream &operator<<(std::ostream &out, NVCVAlphaType alphaType)
{
    return out << priv::GetName(alphaType);
}

std::ostream &operator<<(std::ostream &out, NVCVExtraChannel channelType)
{
    return out << priv::GetName(channelType);
}

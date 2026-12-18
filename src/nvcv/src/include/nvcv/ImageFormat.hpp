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

/**
 * @file ImageFormat.hpp
 *
 * @brief Defines C++ types and functions to handle image formats.
 */

#ifndef NVCV_IMAGE_FORMAT_HPP
#define NVCV_IMAGE_FORMAT_HPP

#include "ColorSpec.hpp"
#include "DataLayout.hpp"
#include "DataType.hpp"
#include "ImageFormat.h"

#include <nvcv/Size.hpp>

#include <array>
#include <iostream>

namespace nvcv {

/**
 *
 * @brief Represents the format of an image, encapsulating various properties like data kind, memory layout, color spec, etc.
 *
 * The `ImageFormat` class is a comprehensive representation of how image data is organized in memory,
 * including its data type, layout, and color information. This format is crucial when processing or
 * manipulating images, as it provides the necessary metadata for correct interpretation of the image data.
 *
 *
 * @defgroup NVCV_CPP_CORE_IMAGETYPE Image Formats
 * @{
 */
class ImageFormat // NOSONAR: public image-format API intentionally groups format accessors.
{
public:
    constexpr ImageFormat();

    /**
     * @brief Constructor that initializes from a native format representation.
     *
     * @param format The native format to initialize from.
     */
    explicit constexpr ImageFormat(NVCVImageFormat format);

    /**
     * @brief Constructs an `ImageFormat` using the provided parameters.
     *
     * @param colorSpec Specification of the color.
     * @param chromaSub Chroma subsampling information.
     * @param memLayout Memory layout type.
     * @param dataKind Kind of data (e.g., float, integer).
     * @param swizzle Channel swizzling information.
     * @param packing0 Primary packing format.
     * @param packing1 Secondary packing format (optional).
     * @param packing2 Tertiary packing format (optional).
     * @param packing3 Quaternary packing format (optional).
     */
    ImageFormat(ColorSpec colorSpec, ChromaSubsampling chromaSub, MemLayout memLayout, DataKind dataKind,
                Swizzle swizzle, Packing packing0, Packing packing1 = Packing::NONE, Packing packing2 = Packing::NONE,
                Packing packing3 = Packing::NONE, AlphaType alphaType = AlphaType::ASSOCIATED,
                const ExtraChannelInfo *exChannelInfo = nullptr);

    /**
     * @brief Constructs an `ImageFormat` using the provided parameters.
     *
     * @param colorModel Model of the color representation (e.g., RGB, YUV).
     * @param colorSpec Specification of the color.
     * @param memLayout Memory layout type.
     * @param dataKind Kind of data (e.g., float, integer).
     * @param swizzle Channel swizzling information.
     * @param packing0 Primary packing format.
     * @param packing1 Secondary packing format (optional).
     * @param packing2 Tertiary packing format (optional).
     * @param packing3 Quaternary packing format (optional).
     */
    ImageFormat(ColorModel colorModel, ColorSpec colorSpec, MemLayout memLayout, DataKind dataKind, Swizzle swizzle,
                Packing packing0, Packing packing1 = Packing::NONE, Packing packing2 = Packing::NONE,
                Packing packing3 = Packing::NONE, AlphaType alphaType = AlphaType::ASSOCIATED,
                const ExtraChannelInfo *exChannelInfo = nullptr);

    /**
     * @brief Constructs an `ImageFormat` using the given memory layout, data kind, swizzle, and packing parameters.
     *
     * @param memLayout Memory layout type.
     * @param dataKind Kind of data (e.g., float, integer).
     * @param swizzle Channel swizzling information.
     * @param packing0 Primary packing format.
     * @param packing1 Secondary packing format (optional).
     * @param packing2 Tertiary packing format (optional).
     * @param packing3 Quaternary packing format (optional).
     */
    ImageFormat(MemLayout memLayout, DataKind dataKind, Swizzle swizzle, Packing packing0,
                Packing packing1 = Packing::NONE, Packing packing2 = Packing::NONE, Packing packing3 = Packing::NONE,
                AlphaType alphaType = AlphaType::ASSOCIATED, const ExtraChannelInfo *exChannelInfo = nullptr);

    /**
     * @brief Constructs an `ImageFormat` using a raw pattern along with other parameters.
     *
     * @param rawPattern Pattern of raw data.
     * @param memLayout Memory layout type.
     * @param dataKind Kind of data (e.g., float, integer).
     * @param swizzle Channel swizzling information.
     * @param packing0 Primary packing format.
     * @param packing1 Secondary packing format (optional).
     * @param packing2 Tertiary packing format (optional).
     * @param packing3 Quaternary packing format (optional).
     */
    ImageFormat(RawPattern rawPattern, MemLayout memLayout, DataKind dataKind, Swizzle swizzle, Packing packing0,
                Packing packing1 = Packing::NONE, Packing packing2 = Packing::NONE, Packing packing3 = Packing::NONE,
                AlphaType alphaType = AlphaType::ASSOCIATED, const ExtraChannelInfo *exChannelInfo = nullptr);

    /// Const versions of `ImageFormat` using the provided parameters.
    static constexpr ImageFormat ConstCreate(ColorSpec colorSpec, ChromaSubsampling chromaSub, MemLayout memLayout,
                                             DataKind dataKind, Swizzle swizzle, Packing packing0,
                                             Packing packing1 = Packing::NONE, Packing packing2 = Packing::NONE,
                                             Packing   packing3  = Packing::NONE,
                                             AlphaType alphaType = AlphaType::ASSOCIATED);

    static constexpr ImageFormat ConstCreate(ColorModel colorModel, ColorSpec colorSpec, MemLayout memLayout,
                                             DataKind dataKind, Swizzle swizzle, Packing packing0,
                                             Packing packing1 = Packing::NONE, Packing packing2 = Packing::NONE,
                                             Packing   packing3  = Packing::NONE,
                                             AlphaType alphaType = AlphaType::ASSOCIATED);

    static constexpr ImageFormat ConstCreate(MemLayout memLayout, DataKind dataKind, Swizzle swizzle, Packing packing0,
                                             Packing packing1 = Packing::NONE, Packing packing2 = Packing::NONE,
                                             Packing   packing3  = Packing::NONE,
                                             AlphaType alphaType = AlphaType::ASSOCIATED);

    static constexpr ImageFormat ConstCreate(RawPattern rawPattern, MemLayout memLayout, DataKind dataKind,
                                             Swizzle swizzle, Packing packing0, Packing packing1 = Packing::NONE,
                                             Packing packing2 = Packing::NONE, Packing packing3 = Packing::NONE,
                                             AlphaType alphaType = AlphaType::ASSOCIATED);

    /**
     * @brief Creates an `ImageFormat` from a given FourCC code and other parameters.
     *
     * @param fourcc The FourCC code representing the format.
     * @param colorSpec Specification of the color.
     * @param memLayout Memory layout type.
     *
     * @return An `ImageFormat` object constructed from the FourCC code.
     */
    static ImageFormat FromFourCC(uint32_t fourcc, ColorSpec colorSpec, MemLayout memLayout);

    /**
     * @brief Creates an `ImageFormat` that represents a combination of multiple image planes.
     *
     * @param plane0 Primary image plane format.
     * @param plane1 Secondary image plane format (optional).
     * @param plane2 Tertiary image plane format (optional).
     * @param plane3 Quaternary image plane format (optional).
     *
     * @return An `ImageFormat` object representing multiple image planes.
     */
    static ImageFormat FromPlanes(ImageFormat plane0, ImageFormat plane1 = {}, ImageFormat plane2 = {},
                                  ImageFormat plane3 = {});

    explicit constexpr        operator NVCVImageFormat() const noexcept;
    explicit constexpr        operator bool() const noexcept;
    constexpr NVCVImageFormat cvalue() const noexcept;

    constexpr bool operator==(ImageFormat that) const noexcept;
    constexpr bool operator!=(ImageFormat that) const noexcept;
    constexpr bool operator<(ImageFormat that) const noexcept;
    constexpr bool operator==(NVCVImageFormat that) const noexcept;
    constexpr bool operator!=(NVCVImageFormat that) const noexcept;

    ImageFormat dataKind(DataKind dataKind) const;
    DataKind    dataKind() const;

    ImageFormat memLayout(MemLayout newMemLayout) const;
    MemLayout   memLayout() const;

    ImageFormat colorSpec(ColorSpec newColorSpec) const;
    ColorSpec   colorSpec() const;

    ImageFormat       chromaSubsampling(ChromaSubsampling css) const;
    ChromaSubsampling chromaSubsampling() const;

    ImageFormat rawPattern(RawPattern newRawPattern) const;
    RawPattern  rawPattern() const;

    AlphaType   alphaType() const;
    ImageFormat alphaType(AlphaType newAlphaType) const;

    void        extraChannelInfo(ExtraChannelInfo *exChannelInfo) const;
    ImageFormat extraChannelInfo(const ExtraChannelInfo *newExChannelInfo) const;

    Swizzle                swizzle() const;
    ColorModel             colorModel() const;
    int32_t                numChannels() const;
    std::array<int32_t, 4> bitsPerChannel() const;
    uint32_t               fourCC() const;
    int32_t                numPlanes() const;

    ImageFormat swizzleAndPacking(Swizzle newSwizzle, Packing newPacking0, Packing newPacking1, Packing newPacking2,
                                  Packing newPacking3) const;

    Packing     planePacking(int32_t plane) const;
    int32_t     planePixelStrideBytes(int32_t plane) const;
    DataType    planeDataType(int32_t plane) const;
    int32_t     planeNumChannels(int32_t plane) const;
    int32_t     planeBitsPerPixel(int32_t plane) const;
    int32_t     planeRowAlignment(int32_t plane) const;
    Size2D      planeSize(Size2D imgSize, int32_t plane) const;
    Swizzle     planeSwizzle(int32_t plane) const;
    ImageFormat planeFormat(int32_t plane) const;

private:
    NVCVImageFormat m_format;
};

std::ostream &operator<<(std::ostream &out, ImageFormat fmt);

bool HasSameDataLayout(ImageFormat a, ImageFormat b);

constexpr ImageFormat::ImageFormat()
    : m_format(NVCV_IMAGE_FORMAT_NONE)
{
}

constexpr ImageFormat::ImageFormat(NVCVImageFormat format)
    : m_format(format)
{
}

#ifndef DOXYGEN_SHOULD_SKIP_THIS

/** Used when no image format is defined. */
constexpr ImageFormat FMT_NONE{NVCV_IMAGE_FORMAT_NONE};

/** Single plane with one 8-bit unsigned integer channel. */
constexpr ImageFormat FMT_U8{NVCV_IMAGE_FORMAT_U8};

/** Single plane with two 8-bit unsigned integer channels. */
constexpr ImageFormat FMT_2U8{NVCV_IMAGE_FORMAT_2U8};

/** Two planes with one 8-bit unsigned integer channel each. */
constexpr ImageFormat FMT_2U8p{NVCV_IMAGE_FORMAT_2U8p};

/** Single plane with one block-linear 8-bit unsigned integer channel. */
constexpr ImageFormat FMT_U8_BL{NVCV_IMAGE_FORMAT_U8_BL};

/** Single plane with one 8-bit signed integer channel. */
constexpr ImageFormat FMT_S8{NVCV_IMAGE_FORMAT_S8};

/** Single plane with one 16-bit unsigned integer channel. */
constexpr ImageFormat FMT_U16{NVCV_IMAGE_FORMAT_U16};

/** Single plane with one 32-bit unsigned integer channel. */
constexpr ImageFormat FMT_U32{NVCV_IMAGE_FORMAT_U32};

/** Single plane with one 32-bit signed integer channel.*/
constexpr ImageFormat FMT_S32{NVCV_IMAGE_FORMAT_S32};

/** Single plane with one 16-bit signed integer channel.*/
constexpr ImageFormat FMT_S16{NVCV_IMAGE_FORMAT_S16};

/** Single plane with one block-linear 16-bit signed integer channel.*/
constexpr ImageFormat FMT_S16_BL{NVCV_IMAGE_FORMAT_S16_BL};

/** Single plane with two interleaved 16-bit signed integer channel.*/
constexpr ImageFormat FMT_2S16{NVCV_IMAGE_FORMAT_2S16};

/** Single plane with two interleaved block-linear 16-bit signed integer channel.*/
constexpr ImageFormat FMT_2S16_BL{NVCV_IMAGE_FORMAT_2S16_BL};

/** Single plane with one 16-bit floating point channel. */
constexpr ImageFormat FMT_F16{NVCV_IMAGE_FORMAT_F16};

/** Single plane with one 32-bit floating point channel. */
constexpr ImageFormat FMT_F32{NVCV_IMAGE_FORMAT_F32};

/** Single plane with one 64-bit floating point channel. */
constexpr ImageFormat FMT_F64{NVCV_IMAGE_FORMAT_F64};

/** Single plane with two interleaved 16-bit floating point channels. */
constexpr ImageFormat FMT_2F16{NVCV_IMAGE_FORMAT_2F16};

/** Single plane with two interleaved 32-bit floating point channels. */
constexpr ImageFormat FMT_2F32{NVCV_IMAGE_FORMAT_2F32};

/** Single plane with one 64-bit complex floating point channel. */
constexpr ImageFormat FMT_C64{NVCV_IMAGE_FORMAT_C64};

/** Single plane with two interleaved 64-bit complex floating point channels. */
constexpr ImageFormat FMT_2C64{NVCV_IMAGE_FORMAT_2C64};

/** Single plane with one 128-bit complex floating point channel. */
constexpr ImageFormat FMT_C128{NVCV_IMAGE_FORMAT_C128};

/** Single plane with two interleaved 128-bit complex floating point channels. */
constexpr ImageFormat FMT_2C128{NVCV_IMAGE_FORMAT_2C128};

/** Single plane with one pitch-linear 8-bit unsigned integer channel with limited-range luma (grayscale) information.
     *  Values range from 16 to 235. Below this range is considered black, above is considered white.
     */
constexpr ImageFormat FMT_Y8{NVCV_IMAGE_FORMAT_Y8};

/** Single plane with one block-linear 8-bit unsigned integer channel with limited-range luma (grayscale) information.
     *  Values range from 16 to 235. Below this range is considered black, above is considered white.
     */
constexpr ImageFormat FMT_Y8_BL{NVCV_IMAGE_FORMAT_Y8_BL};

/** Single plane with one pitch-linear 8-bit unsigned integer channel with full-range luma (grayscale) information.
     *  Values range from 0 to 255.
     */
constexpr ImageFormat FMT_Y8_ER{NVCV_IMAGE_FORMAT_Y8_ER};

/** Single plane with one block-linear 8-bit unsigned integer channel with full-range luma (grayscale) information.
     *  Values range from 0 to 255.
     */
constexpr ImageFormat FMT_Y8_ER_BL{NVCV_IMAGE_FORMAT_Y8_ER_BL};

/** Single plane with one pitch-linear 16-bit unsigned integer channel with limited-range luma (grayscale) information.
     *  Values range from 4096 to 60160. Below this range is considered black, above is considered white.
     */
constexpr ImageFormat FMT_Y16{NVCV_IMAGE_FORMAT_Y16};

/** Single plane with one block-linear 16-bit unsigned integer channel with limited-range luma (grayscale) information.
     *  Values range from 4096 to 60160. Below this range is considered black, above is considered white.
     */
constexpr ImageFormat FMT_Y16_BL{NVCV_IMAGE_FORMAT_Y16_BL};

/** Single plane with one pitch-linear 16-bit unsigned integer channel with full-range luma (grayscale) information.
     *  Values range from 0 to 65535.
     */
constexpr ImageFormat FMT_Y16_ER{NVCV_IMAGE_FORMAT_Y16_ER};

/** Single plane with one block-linear 16-bit unsigned integer channel with full-range luma (grayscale) information.
     *  Values range from 0 to 65535.
     */
constexpr ImageFormat FMT_Y16_ER_BL{NVCV_IMAGE_FORMAT_Y16_ER_BL};

/** YUV420sp 8-bit pitch-linear format with limited range.
     *  Format is composed of two planes:
     *  1. One 8-bit channel with luma (Y'). Values range from 16 to 235.
     *  2. Two interleaved 8-bit channels with chroma (Cb,Cr).
     *     Values range from 16 to 240. Resolution is half of luma plane,
     *     both horizontally and vertically.
     *     For a given pixel, Cb channel has lower memory address than Cr.
     */
constexpr ImageFormat FMT_NV12{NVCV_IMAGE_FORMAT_NV12};

/** YUV420sp 8-bit block-linear format with limited range.
     *  Format is composed of two planes:
     *  1. One 8-bit channel with luma (Y'). Values range from 16 to 235.
     *  2. Two interleaved 8-bit channels with chroma (Cb,Cr).
     *     Values range from 0 to 255. Resolution is half of luma plane,
     *     both horizontally and vertically.
     *     For a given pixel, Cb channel has lower memory address than Cr.
     */
constexpr ImageFormat FMT_NV12_BL{NVCV_IMAGE_FORMAT_NV12_BL};

/** YUV420sp 8-bit pitch-linear format with full range.
     *  Format is composed of two planes:
     *  1. One 8-bit channel with luma (Y'). Values range from 0 to 255.
     *  2. Two interleaved 8-bit channels with chroma (Cb,Cr).
     *     Values range from 0 to 255. Resolution is half of luma plane,
     *     both horizontally and vertically.
     *     For a given pixel, Cb channel has lower memory address than Cr.
     */
constexpr ImageFormat FMT_NV12_ER{NVCV_IMAGE_FORMAT_NV12_ER};

/** YUV420sp 8-bit block-linear format with full range.
     *  Format is composed of two planes:
     *  1. One 8-bit channel with luma (Y'). Values range from 0 to 255.
     *  2. Two interleaved 8-bit channels with chroma (Cb,Cr).
     *     Values range from 0 to 255. Resolution is half of luma plane,
     *     both horizontally and vertically.
     *     For a given pixel, Cb channel has lower memory address than Cr.
     */
constexpr ImageFormat FMT_NV12_ER_BL{NVCV_IMAGE_FORMAT_NV12_ER_BL};

/** YUV420sp 8-bit pitch-linear format with full range.
     *  Format is composed of two planes:
     *  1. One 8-bit channel with luma (Y'). Values range from 16 to 235.
     *  2. Two interleaved 8-bit channels with chroma (Cr,Cb).
     *     Values range from 0 to 255. Resolution is half of luma plane,
     *     both horizontally and vertically.
     *     For a given pixel, Cb channel has lower memory address than Cr.
     */
constexpr ImageFormat FMT_NV21{NVCV_IMAGE_FORMAT_NV21};

/** YUV420sp 8-bit pitch-linear format with full range.
     *  Format is composed of two planes:
     *  1. One 8-bit channel with luma (Y'). Values range from 0 to 255.
     *  2. Two interleaved 8-bit channels with chroma (Cr,Cb).
     *     Values range from 0 to 255. Resolution is half of luma plane,
     *     both horizontally and vertically.
     *     For a given pixel, Cb channel has lower memory address than Cr.
     */
constexpr ImageFormat FMT_NV21_ER{NVCV_IMAGE_FORMAT_NV21_ER};

/** YUV444sp 8-bit pitch-linear format with limited range.
     *  Format is composed of two planes:
     *  1. One 8-bit channel with luma (Y'). Values range from 16 to 235.
     *  2. Two interleaved 8-bit channels with chroma (Cb,Cr).
     *     Values range from 16 to 240. It has the same resolution as luma plane.
     *     For a given pixel, Cb channel has lower memory address than Cr.
     */
constexpr ImageFormat FMT_NV24{NVCV_IMAGE_FORMAT_NV24};

/** YUV444sp 8-bit block-linear format with limited range.
     *  Format is composed of two planes:
     *  1. One 8-bit channel with luma (Y'). Values range from 16 to 235.
     *  2. Two interleaved 8-bit channels with chroma (Cb,Cr).
     *     Values range from 0 to 255. It has the same resolution as luma plane.
     *     For a given pixel, Cb channel has lower memory address than Cr.
     */
constexpr ImageFormat FMT_NV24_BL{NVCV_IMAGE_FORMAT_NV24_BL};

/** YUV444sp 8-bit pitch-linear format with full range.
     *  Format is composed of two planes:
     *  1. One 8-bit channel with luma (Y'). Values range from 0 to 255.
     *  2. Two interleaved 8-bit channels with chroma (Cb,Cr).
     *     Values range from 0 to 255. It has the same resolution as luma plane.
     *     For a given pixel, Cb channel has lower memory address than Cr.
     */
constexpr ImageFormat FMT_NV24_ER{NVCV_IMAGE_FORMAT_NV24_ER};

/** YUV444sp 8-bit block-linear format with full range.
     *  Format is composed of two planes:
     *  1. One 8-bit channel with luma (Y'). Values range from 0 to 255.
     *  2. Two interleaved 8-bit channels with chroma (Cb,Cr).
     *     Values range from 0 to 255. It has the same resolution as luma plane.
     *     For a given pixel, Cb channel has lower memory address than Cr.
     */
constexpr ImageFormat FMT_NV24_ER_BL{NVCV_IMAGE_FORMAT_NV24_ER_BL};

/** YUV422 8-bit pitch-linear format in one plane with UYVY ordering and limited range. */
constexpr ImageFormat FMT_UYVY{NVCV_IMAGE_FORMAT_UYVY};

/** YUV422 8-bit block-linear format in one plane with UYVY ordering and limited range. */
constexpr ImageFormat FMT_UYVY_BL{NVCV_IMAGE_FORMAT_UYVY_BL};

/** YUV422 8-bit pitch-linear format in one plane with UYVY ordering and full range. */
constexpr ImageFormat FMT_UYVY_ER{NVCV_IMAGE_FORMAT_UYVY_ER};

/** YUV422 8-bit block-linear format in one plane with UYVY ordering and full range. */
constexpr ImageFormat FMT_UYVY_ER_BL{NVCV_IMAGE_FORMAT_UYVY_ER_BL};

/** YUV422 8-bit pitch-linear format in one plane with VYUY ordering and limited range. */
constexpr ImageFormat FMT_VYUY{NVCV_IMAGE_FORMAT_VYUY};

/** YUV422 8-bit block-linear format in one plane with VYUY ordering and limited range. */
constexpr ImageFormat FMT_VYUY_BL{NVCV_IMAGE_FORMAT_VYUY_BL};

/** YUV422 8-bit pitch-linear format in one plane with VYUY ordering and full range. */
constexpr ImageFormat FMT_VYUY_ER{NVCV_IMAGE_FORMAT_VYUY_ER};

/** YUV422 8-bit block-linear format in one plane with VYUY ordering and full range. */
constexpr ImageFormat FMT_VYUY_ER_BL{NVCV_IMAGE_FORMAT_VYUY_ER_BL};

/** YUV422 8-bit pitch-linear format in one plane with YUYV ordering and limited range.
     *  Also known as YUY2 format.
     */
constexpr ImageFormat FMT_YUYV{NVCV_IMAGE_FORMAT_YUYV};

/** YUV422 8-bit block-linear format in one plane with YUYV ordering and limited range.
     *  Also known as YUY2 format.
     */
constexpr ImageFormat FMT_YUYV_BL{NVCV_IMAGE_FORMAT_YUYV_BL};

/** YUV422 8-bit pitch-linear format in one plane with YUYV ordering and full range.
     *  Also known as YUY2 format.
     */
constexpr ImageFormat FMT_YUYV_ER{NVCV_IMAGE_FORMAT_YUYV_ER};

/** YUV422 8-bit block-linear format in one plane with YUYV ordering and full range.
     *  Also known as YUY2 format.
     */
constexpr ImageFormat FMT_YUYV_ER_BL{NVCV_IMAGE_FORMAT_YUYV_ER_BL};

/** Single plane with interleaved YUV 8-bit channel. */
constexpr ImageFormat FMT_YUV8{NVCV_IMAGE_FORMAT_YUV8};

/** Planar YUV unsigned 8-bit per channel with limited range. */
constexpr ImageFormat FMT_YUV8p{NVCV_IMAGE_FORMAT_YUV8p};

/** Planar YUV unsigned 8-bit per channel with full range. */
constexpr ImageFormat FMT_YUV8p_ER{NVCV_IMAGE_FORMAT_YUV8p_ER};

/** Single pitch-linear plane with interleaved full-range 8-bit grayscale and unassociated alpha. */
constexpr ImageFormat FMT_LA8{NVCV_IMAGE_FORMAT_LA8};

/** Two full-resolution pitch-linear planes with full-range 8-bit grayscale and unassociated alpha. */
constexpr ImageFormat FMT_LA8p{NVCV_IMAGE_FORMAT_LA8p};

/** Single plane with interleaved RGB 8-bit channel. */
constexpr ImageFormat FMT_RGB8{NVCV_IMAGE_FORMAT_RGB8};

/** Single plane with interleaved BGR 8-bit channel. */
constexpr ImageFormat FMT_BGR8{NVCV_IMAGE_FORMAT_BGR8};

/** Single plane with interleaved RGBA 8-bit channel. */
constexpr ImageFormat FMT_RGBA8{NVCV_IMAGE_FORMAT_RGBA8};

/** Single plane with interleaved BGRA 8-bit channel. */
constexpr ImageFormat FMT_BGRA8{NVCV_IMAGE_FORMAT_BGRA8};

/** Planar RGB unsigned 8-bit per channel. */
constexpr ImageFormat FMT_RGB8p{NVCV_IMAGE_FORMAT_RGB8p};

/** Planar BGR unsigned 8-bit per channel. */
constexpr ImageFormat FMT_BGR8p{NVCV_IMAGE_FORMAT_BGR8p};

/** Planar RGBA unsigned 8-bit per channel. */
constexpr ImageFormat FMT_RGBA8p{NVCV_IMAGE_FORMAT_RGBA8p};

/** Planar BGRA unsigned 8-bit per channel. */
constexpr ImageFormat FMT_BGRA8p{NVCV_IMAGE_FORMAT_BGRA8p};

/** Single plane with interleaved RGB float16 channel. */
constexpr ImageFormat FMT_RGBf16{NVCV_IMAGE_FORMAT_RGBf16};

/** Single plane with interleaved BGR float16 channel. */
constexpr ImageFormat FMT_BGRf16{NVCV_IMAGE_FORMAT_BGRf16};

/** Single plane with interleaved RGBA float16 channel. */
constexpr ImageFormat FMT_RGBAf16{NVCV_IMAGE_FORMAT_RGBAf16};

/** Single plane with interleaved BGRA float16 channel. */
constexpr ImageFormat FMT_BGRAf16{NVCV_IMAGE_FORMAT_BGRAf16};

/** Planar RGB unsigned float16 per channel. */
constexpr ImageFormat FMT_RGBf16p{NVCV_IMAGE_FORMAT_RGBf16p};

/** Planar BGR unsigned float16 per channel. */
constexpr ImageFormat FMT_BGRf16p{NVCV_IMAGE_FORMAT_BGRf16p};

/** Planar RGBA unsigned float16 per channel. */
constexpr ImageFormat FMT_RGBAf16p{NVCV_IMAGE_FORMAT_RGBAf16p};

/** Planar BGRA unsigned float16 per channel. */
constexpr ImageFormat FMT_BGRAf16p{NVCV_IMAGE_FORMAT_BGRAf16p};

/** Single plane with interleaved RGB float32 channel. */
constexpr ImageFormat FMT_RGBf32{NVCV_IMAGE_FORMAT_RGBf32};

/** Single plane with interleaved BGR float32 channel. */
constexpr ImageFormat FMT_BGRf32{NVCV_IMAGE_FORMAT_BGRf32};

/** Single plane with interleaved RGBA float32 channel. */
constexpr ImageFormat FMT_RGBAf32{NVCV_IMAGE_FORMAT_RGBAf32};

/** Single plane with interleaved BGRA float32 channel. */
constexpr ImageFormat FMT_BGRAf32{NVCV_IMAGE_FORMAT_BGRAf32};

/** Planar RGB unsigned float32 per channel. */
constexpr ImageFormat FMT_RGBf32p{NVCV_IMAGE_FORMAT_RGBf32p};

/** Planar BGR unsigned float32 per channel. */
constexpr ImageFormat FMT_BGRf32p{NVCV_IMAGE_FORMAT_BGRf32p};

/** Planar RGBA unsigned float32 per channel. */
constexpr ImageFormat FMT_RGBAf32p{NVCV_IMAGE_FORMAT_RGBAf32p};

/** Planar BGRA unsigned float32 per channel. */
constexpr ImageFormat FMT_BGRAf32p{NVCV_IMAGE_FORMAT_BGRAf32p};

/** Single plane with interleaved HSV 8-bit channel. */
constexpr ImageFormat FMT_HSV8{NVCV_IMAGE_FORMAT_HSV8};

/** Single plane with interleaved CIE L*a*b* unsigned 8-bit channels. */
constexpr ImageFormat FMT_LAB8{NVCV_IMAGE_FORMAT_LAB8};

/** Planar CIE L*a*b* unsigned 8-bit channels. */
constexpr ImageFormat FMT_LAB8p{NVCV_IMAGE_FORMAT_LAB8p};

/** Single plane with interleaved CIE L*a*b* float16 channels. */
constexpr ImageFormat FMT_LABf16{NVCV_IMAGE_FORMAT_LABf16};

/** Planar CIE L*a*b* float16 channels. */
constexpr ImageFormat FMT_LABf16p{NVCV_IMAGE_FORMAT_LABf16p};

/** Single plane with interleaved CIE L*a*b* float32 channels. */
constexpr ImageFormat FMT_LABf32{NVCV_IMAGE_FORMAT_LABf32};

/** Planar CIE L*a*b* float32 channels. */
constexpr ImageFormat FMT_LABf32p{NVCV_IMAGE_FORMAT_LABf32p};

/** Single plane with interleaved CMYK unsigned 8-bit channel. */
constexpr ImageFormat FMT_CMYK8{NVCV_IMAGE_FORMAT_CMYK8};

/** Single plane with interleaved YCCK unsigned 8-bit channel. */
constexpr ImageFormat FMT_YCCK8{NVCV_IMAGE_FORMAT_YCCK8};

/** Single plane with interleaved RGBA 8-bit channel with alpha channel is unassociated */
constexpr ImageFormat FMT_RGBA8_UNASSOCIATED_ALPHA{NVCV_IMAGE_FORMAT_RGBA8_UNASSOCIATED_ALPHA};

/** Single plane with interleaved RGB 8-bit channel and 1 extra 8-bit unspecified channel */
constexpr ImageFormat FMT_RGB8_1U_U8{NVCV_IMAGE_FORMAT_RGB8_1U_U8};

/** Single plane with interleaved RGB 8-bit channel and 7 extra 8-bit unspecified channel */
constexpr ImageFormat FMT_RGB8_7U_U8{NVCV_IMAGE_FORMAT_RGB8_7U_U8};

/** Single plane with interleaved RGBA 8-bit channels and 3 extra 16-bit unspecified channel */
constexpr ImageFormat FMT_RGBA8_3U_U16{NVCV_IMAGE_FORMAT_RGBA8_3U_U16};

/** Single plane with interleaved RGBA 8-bit channel and 3 extra 32-bit unsigned int 3D position channels */
constexpr ImageFormat FMT_RGBA8_3POS3D_U32{NVCV_IMAGE_FORMAT_RGBA8_3POS3D_U32};

/** Single plane with interleaved RGB 8-bit channel and 3 extra 32-bit float depth channels */
constexpr ImageFormat FMT_RGB8_3D_F32{NVCV_IMAGE_FORMAT_RGB8_3D_F32};

#endif

inline ImageFormat::ImageFormat(ColorSpec colorSpec, ChromaSubsampling chromaSub, MemLayout memLayout,
                                DataKind dataKind, Swizzle swizzle, Packing packing0, Packing packing1,
                                Packing packing2, Packing packing3, AlphaType alphaType,
                                const ExtraChannelInfo *exChannelInfo)
{
    detail::CheckThrow(nvcvMakeYCbCrImageFormat(
        &m_format, static_cast<NVCVColorSpec>(colorSpec), static_cast<NVCVChromaSubsampling>(chromaSub),
        static_cast<NVCVMemLayout>(memLayout), static_cast<NVCVDataKind>(dataKind), static_cast<NVCVSwizzle>(swizzle),
        static_cast<NVCVPacking>(packing0), static_cast<NVCVPacking>(packing1), static_cast<NVCVPacking>(packing2),
        static_cast<NVCVPacking>(packing3), static_cast<NVCVAlphaType>(alphaType), exChannelInfo));
}

constexpr ImageFormat ImageFormat::ConstCreate(ColorSpec colorSpec, ChromaSubsampling chromaSub, MemLayout memLayout,
                                               DataKind dataKind, Swizzle swizzle, Packing packing0, Packing packing1,
                                               Packing packing2, Packing packing3, AlphaType alphaType)
{
    return ImageFormat{NVCV_MAKE_YCbCr_IMAGE_FORMAT(
        static_cast<NVCVColorSpec>(colorSpec), static_cast<NVCVChromaSubsampling>(chromaSub),
        static_cast<NVCVMemLayout>(memLayout), static_cast<NVCVDataKind>(dataKind), static_cast<NVCVSwizzle>(swizzle),
        static_cast<NVCVAlphaType>(alphaType), 4, static_cast<NVCVPacking>(packing0),
        static_cast<NVCVPacking>(packing1), static_cast<NVCVPacking>(packing2), static_cast<NVCVPacking>(packing3))};
}

inline ImageFormat::ImageFormat(ColorModel colorModel, ColorSpec colorSpec, MemLayout memLayout, DataKind dataKind,
                                Swizzle swizzle, Packing packing0, Packing packing1, Packing packing2, Packing packing3,
                                AlphaType alphaType, const ExtraChannelInfo *exChannelInfo)
{
    detail::CheckThrow(nvcvMakeColorImageFormat(
        &m_format, static_cast<NVCVColorModel>(colorModel), static_cast<NVCVColorSpec>(colorSpec),
        static_cast<NVCVMemLayout>(memLayout), static_cast<NVCVDataKind>(dataKind), static_cast<NVCVSwizzle>(swizzle),
        static_cast<NVCVPacking>(packing0), static_cast<NVCVPacking>(packing1), static_cast<NVCVPacking>(packing2),
        static_cast<NVCVPacking>(packing3), static_cast<NVCVAlphaType>(alphaType), exChannelInfo));
}

constexpr ImageFormat ImageFormat::ConstCreate(ColorModel colorModel, ColorSpec colorSpec, MemLayout memLayout,
                                               DataKind dataKind, Swizzle swizzle, Packing packing0, Packing packing1,
                                               Packing packing2, Packing packing3, AlphaType alphaType)
{
    return ImageFormat{NVCV_MAKE_COLOR_IMAGE_FORMAT(
        static_cast<NVCVColorModel>(colorModel), static_cast<NVCVColorSpec>(colorSpec),
        static_cast<NVCVMemLayout>(memLayout), static_cast<NVCVDataKind>(dataKind), static_cast<NVCVSwizzle>(swizzle),
        static_cast<NVCVAlphaType>(alphaType), 4, static_cast<NVCVPacking>(packing0),
        static_cast<NVCVPacking>(packing1), static_cast<NVCVPacking>(packing2), static_cast<NVCVPacking>(packing3))};
}

inline ImageFormat::ImageFormat(MemLayout memLayout, DataKind dataKind, Swizzle swizzle, Packing packing0,
                                Packing packing1, Packing packing2, Packing packing3, AlphaType alphaType,
                                const ExtraChannelInfo *exChannelInfo)
{
    detail::CheckThrow(nvcvMakeNonColorImageFormat(
        &m_format, static_cast<NVCVMemLayout>(memLayout), static_cast<NVCVDataKind>(dataKind),
        static_cast<NVCVSwizzle>(swizzle), static_cast<NVCVPacking>(packing0), static_cast<NVCVPacking>(packing1),
        static_cast<NVCVPacking>(packing2), static_cast<NVCVPacking>(packing3), static_cast<NVCVAlphaType>(alphaType),
        exChannelInfo));
}

constexpr ImageFormat ImageFormat::ConstCreate(MemLayout memLayout, DataKind dataKind, Swizzle swizzle,
                                               Packing packing0, Packing packing1, Packing packing2, Packing packing3,
                                               AlphaType alphaType)
{
    return ImageFormat{NVCV_MAKE_NONCOLOR_IMAGE_FORMAT(
        static_cast<NVCVMemLayout>(memLayout), static_cast<NVCVDataKind>(dataKind), static_cast<NVCVSwizzle>(swizzle),
        static_cast<NVCVAlphaType>(alphaType), 4, static_cast<NVCVPacking>(packing0),
        static_cast<NVCVPacking>(packing1), static_cast<NVCVPacking>(packing2), static_cast<NVCVPacking>(packing3))};
}

inline ImageFormat::ImageFormat(RawPattern rawPattern, MemLayout memLayout, DataKind dataKind, Swizzle swizzle,
                                Packing packing0, Packing packing1, Packing packing2, Packing packing3,
                                AlphaType alphaType, const ExtraChannelInfo *exChannelInfo)
{
    detail::CheckThrow(nvcvMakeRawImageFormat(
        &m_format, static_cast<NVCVRawPattern>(rawPattern), static_cast<NVCVMemLayout>(memLayout),
        static_cast<NVCVDataKind>(dataKind), static_cast<NVCVSwizzle>(swizzle), static_cast<NVCVPacking>(packing0),
        static_cast<NVCVPacking>(packing1), static_cast<NVCVPacking>(packing2), static_cast<NVCVPacking>(packing3),
        static_cast<NVCVAlphaType>(alphaType), exChannelInfo));
}

constexpr ImageFormat ImageFormat::ConstCreate(RawPattern rawPattern, MemLayout memLayout, DataKind dataKind,
                                               Swizzle swizzle, Packing packing0, Packing packing1, Packing packing2,
                                               Packing packing3, AlphaType alphaType)
{
    return ImageFormat{NVCV_MAKE_RAW_IMAGE_FORMAT(
        static_cast<NVCVRawPattern>(rawPattern), static_cast<NVCVMemLayout>(memLayout),
        static_cast<NVCVDataKind>(dataKind), static_cast<NVCVSwizzle>(swizzle), static_cast<NVCVAlphaType>(alphaType),
        4, static_cast<NVCVPacking>(packing0), static_cast<NVCVPacking>(packing1), static_cast<NVCVPacking>(packing2),
        static_cast<NVCVPacking>(packing3))};
}

inline ImageFormat ImageFormat::FromFourCC(uint32_t fourcc, ColorSpec colorSpec, MemLayout memLayout)
{
    NVCVImageFormat out;
    detail::CheckThrow(nvcvMakeImageFormatFromFourCC(&out, fourcc, static_cast<NVCVColorSpec>(colorSpec),
                                                     static_cast<NVCVMemLayout>(memLayout)));
    return ImageFormat{out};
}

inline ImageFormat ImageFormat::FromPlanes(ImageFormat plane0, ImageFormat plane1, ImageFormat plane2,
                                           ImageFormat plane3)
{
    NVCVImageFormat fmt;

    detail::CheckThrow(
        nvcvMakeImageFormatFromPlanes(&fmt, static_cast<NVCVImageFormat>(plane0), static_cast<NVCVImageFormat>(plane1),
                                      static_cast<NVCVImageFormat>(plane2), static_cast<NVCVImageFormat>(plane3)));
    return ImageFormat{fmt};
}

constexpr ImageFormat::operator NVCVImageFormat() const noexcept
{
    return m_format;
}

constexpr ImageFormat::operator bool() const noexcept
{
    return m_format != NVCV_IMAGE_FORMAT_NONE;
}

constexpr NVCVImageFormat ImageFormat::cvalue() const noexcept
{
    return m_format;
}

constexpr bool ImageFormat::operator==(ImageFormat that) const noexcept
{
    return m_format == that.cvalue();
}

constexpr bool ImageFormat::operator!=(ImageFormat that) const noexcept
{
    return !operator==(that);
}

constexpr bool ImageFormat::operator<(ImageFormat that) const noexcept
{
    return m_format < that.m_format;
}

constexpr bool ImageFormat::operator==(NVCVImageFormat that) const noexcept
{
    return m_format == that;
}

constexpr bool ImageFormat::operator!=(NVCVImageFormat that) const noexcept
{
    return !operator==(that);
}

inline ImageFormat ImageFormat::dataKind(DataKind newDataKind) const
{
    NVCVImageFormat out = m_format;
    detail::CheckThrow(nvcvImageFormatSetDataKind(&out, static_cast<NVCVDataKind>(newDataKind)));
    return ImageFormat{out};
}

inline DataKind ImageFormat::dataKind() const
{
    NVCVDataKind out;
    detail::CheckThrow(nvcvImageFormatGetDataKind(m_format, &out));
    return static_cast<DataKind>(out);
}

inline ImageFormat ImageFormat::alphaType(AlphaType newAlphaType) const
{
    NVCVImageFormat out = m_format;
    detail::CheckThrow(nvcvImageFormatSetAlphaType(&out, static_cast<NVCVAlphaType>(newAlphaType)));
    return ImageFormat{out};
}

inline AlphaType ImageFormat::alphaType() const
{
    NVCVAlphaType out;
    detail::CheckThrow(nvcvImageFormatGetAlphaType(m_format, &out));
    return static_cast<AlphaType>(out);
}

inline ImageFormat ImageFormat::extraChannelInfo(const ExtraChannelInfo *exChannelInfo) const
{
    NVCVImageFormat out = m_format;
    detail::CheckThrow(nvcvImageFormatSetExtraChannelInfo(&out, exChannelInfo));
    return ImageFormat{out};
}

inline void ImageFormat::extraChannelInfo(ExtraChannelInfo *exChannelInfo) const
{
    detail::CheckThrow(nvcvImageFormatGetExtraChannelInfo(m_format, exChannelInfo));
}

inline ImageFormat ImageFormat::memLayout(MemLayout newMemLayout) const
{
    NVCVImageFormat out = m_format;
    detail::CheckThrow(nvcvImageFormatSetMemLayout(&out, static_cast<NVCVMemLayout>(newMemLayout)));
    return ImageFormat{out};
}

inline MemLayout ImageFormat::memLayout() const
{
    NVCVMemLayout out;
    detail::CheckThrow(nvcvImageFormatGetMemLayout(m_format, &out));
    return static_cast<MemLayout>(out);
}

inline ImageFormat ImageFormat::colorSpec(ColorSpec newColorSpec) const
{
    NVCVImageFormat out = m_format;
    detail::CheckThrow(nvcvImageFormatSetColorSpec(&out, static_cast<NVCVColorSpec>(newColorSpec)));
    return ImageFormat{out};
}

inline ColorSpec ImageFormat::colorSpec() const
{
    NVCVColorSpec out;
    detail::CheckThrow(nvcvImageFormatGetColorSpec(m_format, &out));
    return static_cast<ColorSpec>(out);
}

inline ImageFormat ImageFormat::chromaSubsampling(ChromaSubsampling newCSS) const
{
    NVCVImageFormat out = m_format;
    detail::CheckThrow(nvcvImageFormatSetChromaSubsampling(&out, static_cast<NVCVChromaSubsampling>(newCSS)));
    return ImageFormat{out};
}

inline ChromaSubsampling ImageFormat::chromaSubsampling() const
{
    NVCVChromaSubsampling out;
    detail::CheckThrow(nvcvImageFormatGetChromaSubsampling(m_format, &out));
    return static_cast<ChromaSubsampling>(out);
}

inline ImageFormat ImageFormat::rawPattern(RawPattern newRawPattern) const
{
    NVCVImageFormat out = m_format;
    detail::CheckThrow(nvcvImageFormatSetRawPattern(&out, static_cast<NVCVRawPattern>(newRawPattern)));
    return ImageFormat{out};
}

inline RawPattern ImageFormat::rawPattern() const
{
    NVCVRawPattern out;
    detail::CheckThrow(nvcvImageFormatGetRawPattern(m_format, &out));
    return static_cast<RawPattern>(out);
}

inline Swizzle ImageFormat::swizzle() const
{
    NVCVSwizzle out;
    detail::CheckThrow(nvcvImageFormatGetSwizzle(m_format, &out));
    return static_cast<Swizzle>(out);
}

inline ColorModel ImageFormat::colorModel() const
{
    NVCVColorModel out;
    detail::CheckThrow(nvcvImageFormatGetColorModel(m_format, &out));
    return static_cast<ColorModel>(out);
}

inline int32_t ImageFormat::numChannels() const
{
    int32_t out;
    detail::CheckThrow(nvcvImageFormatGetNumChannels(m_format, &out));
    return out;
}

inline std::array<int32_t, 4> ImageFormat::bitsPerChannel() const
{
    std::array<int32_t, 4> out;
    detail::CheckThrow(nvcvImageFormatGetBitsPerChannel(m_format, &out[0]));
    return out;
}

inline uint32_t ImageFormat::fourCC() const
{
    uint32_t out;
    detail::CheckThrow(nvcvImageFormatToFourCC(m_format, &out));
    return out;
}

inline int32_t ImageFormat::numPlanes() const
{
    int32_t out;
    detail::CheckThrow(nvcvImageFormatGetNumPlanes(m_format, &out));
    return out;
}

inline ImageFormat ImageFormat::swizzleAndPacking(Swizzle newSwizzle, Packing newPacking0, Packing newPacking1,
                                                  Packing newPacking2, Packing newPacking3) const
{
    NVCVImageFormat out = m_format;
    detail::CheckThrow(nvcvImageFormatSetSwizzleAndPacking(
        &out, static_cast<NVCVSwizzle>(newSwizzle), static_cast<NVCVPacking>(newPacking0),
        static_cast<NVCVPacking>(newPacking1), static_cast<NVCVPacking>(newPacking2),
        static_cast<NVCVPacking>(newPacking3)));
    return ImageFormat{out};
}

inline Packing ImageFormat::planePacking(int32_t plane) const
{
    NVCVPacking out;
    detail::CheckThrow(nvcvImageFormatGetPlanePacking(m_format, plane, &out));
    return static_cast<Packing>(out);
}

inline DataType ImageFormat::planeDataType(int32_t plane) const
{
    NVCVDataType out;
    detail::CheckThrow(nvcvImageFormatGetPlaneDataType(m_format, plane, &out));
    return static_cast<DataType>(out);
}

inline int32_t ImageFormat::planePixelStrideBytes(int32_t plane) const
{
    int32_t out;
    detail::CheckThrow(nvcvImageFormatGetPlanePixelStrideBytes(m_format, plane, &out));
    return out;
}

inline int32_t ImageFormat::planeNumChannels(int32_t plane) const
{
    int32_t out;
    detail::CheckThrow(nvcvImageFormatGetPlaneNumChannels(m_format, plane, &out));
    return out;
}

inline int32_t ImageFormat::planeBitsPerPixel(int32_t plane) const
{
    int32_t out;
    detail::CheckThrow(nvcvImageFormatGetPlaneBitsPerPixel(m_format, plane, &out));
    return out;
}

inline int32_t ImageFormat::planeRowAlignment(int32_t plane) const
{
    return planeDataType(plane).alignment();
}

inline Size2D ImageFormat::planeSize(Size2D imgSize, int32_t plane) const
{
    Size2D psize;
    detail::CheckThrow(nvcvImageFormatGetPlaneSize(m_format, plane, imgSize.w, imgSize.h, &psize.w, &psize.h));
    return psize;
}

inline Swizzle ImageFormat::planeSwizzle(int32_t plane) const
{
    NVCVSwizzle out;
    detail::CheckThrow(nvcvImageFormatGetPlaneSwizzle(m_format, plane, &out));
    return static_cast<Swizzle>(out);
}

inline ImageFormat ImageFormat::planeFormat(int32_t plane) const
{
    NVCVImageFormat out;
    detail::CheckThrow(nvcvImageFormatGetPlaneFormat(m_format, plane, &out));
    return ImageFormat{out};
}

inline bool HasSameDataLayout(ImageFormat a, ImageFormat b)
{
    int8_t out;
    detail::CheckThrow(
        nvcvImageFormatHasSameDataLayout(static_cast<NVCVImageFormat>(a), static_cast<NVCVImageFormat>(b), &out));
    return out != 0;
}

inline std::ostream &operator<<(std::ostream &out, ImageFormat fmt)
{
    return out << nvcvImageFormatGetName(static_cast<NVCVImageFormat>(fmt));
}

/**@}*/

} // namespace nvcv

#endif // NVCV_IMAGE_FORMAT_HPP

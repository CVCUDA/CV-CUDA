#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CV-CUDA CvtColor operator benchmark - Python equivalent of BenchCvtColor.cpp"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cvcuda  # noqa: E402
from python_bench_utils import (  # noqa: E402
    get_layout,
    get_input_kind,
    parse_shape,
    get_dtype,
    get_dtype_size,
    get_format_from_dtype,
    create_tensor,
    create_image_batch_varshape,
    create_stream_cache,
    run_benchmark,
)


def _get_layout(state):
    layout = get_layout(state)
    if layout not in ("NHWC", "NCHW", "NCHW_FAKE"):
        state.skip("CvtColor benchmark supports only NHWC, NCHW, and NCHW_FAKE layouts")
        return None
    return layout


def _planar_format(img_format):
    if img_format == cvcuda.Format.YUV8:
        return cvcuda.Format.YUV8p
    if img_format == cvcuda.Format.Y8_ER:
        return img_format
    if img_format == cvcuda.Format.RGB8:
        return cvcuda.Format.RGB8p
    if img_format == cvcuda.Format.BGR8:
        return cvcuda.Format.BGR8p
    if img_format == cvcuda.Format.RGBA8:
        return cvcuda.Format.RGBA8p
    if img_format == cvcuda.Format.LAB8:
        return cvcuda.Format.LAB8p
    raise ValueError("Unsupported planar CvtColor benchmark format")


def _format_for_dtype(img_format, dtype_str, channels, planar):
    dtype = get_dtype(dtype_str)
    prefix = None
    if img_format == cvcuda.Format.BGR8:
        prefix = "BGR"
    elif img_format == cvcuda.Format.LAB8:
        prefix = "LAB"
    suffix = {
        cvcuda.Type.U8: "8",
        cvcuda.Type.F16: "f16",
        cvcuda.Type.F32: "f32",
    }.get(dtype)
    if prefix is not None and suffix is not None:
        planar_suffix = "p" if planar else ""
        return getattr(cvcuda.Format, f"{prefix}{suffix}{planar_suffix}")
    return get_format_from_dtype(dtype_str, channels, planar=planar)


def _conversion_formats(code_str, dtype_str, alpha_conversion):
    code_map = {
        "RGB2YCbCr_BT601_LIMITED": (
            cvcuda.ColorConversion.RGB2YCbCr_BT601_LIMITED,
            cvcuda.Format.RGB8,
            cvcuda.Format.YUV8,
            3,
            3,
        ),
        "BGR2YCbCr_BT601_LIMITED": (
            cvcuda.ColorConversion.BGR2YCbCr_BT601_LIMITED,
            cvcuda.Format.BGR8,
            cvcuda.Format.YUV8,
            3,
            3,
        ),
        "YCbCr2RGB_BT601_LIMITED": (
            cvcuda.ColorConversion.YCbCr2RGB_BT601_LIMITED,
            cvcuda.Format.YUV8,
            cvcuda.Format.RGB8,
            3,
            3,
        ),
        "YCbCr2BGR_BT601_LIMITED": (
            cvcuda.ColorConversion.YCbCr2BGR_BT601_LIMITED,
            cvcuda.Format.YUV8,
            cvcuda.Format.BGR8,
            3,
            3,
        ),
        "GRAY2YCbCr_BT601_LIMITED": (
            cvcuda.ColorConversion.GRAY2YCbCr_BT601_LIMITED,
            cvcuda.Format.Y8_ER,
            cvcuda.Format.YUV8,
            1,
            3,
        ),
        "YCbCr2GRAY_BT601_LIMITED": (
            cvcuda.ColorConversion.YCbCr2GRAY_BT601_LIMITED,
            cvcuda.Format.YUV8,
            cvcuda.Format.Y8_ER,
            3,
            1,
        ),
        "RGB2BGR": (
            cvcuda.ColorConversion.RGB2BGR,
            cvcuda.Format.RGB8,
            cvcuda.Format.BGR8,
            3,
            3,
        ),
        "RGB2RGBA": (
            cvcuda.ColorConversion.RGB2RGBA,
            cvcuda.Format.RGB8,
            cvcuda.Format.RGBA8,
            3,
            4,
        ),
        "RGBA2RGB": (
            cvcuda.ColorConversion.RGBA2RGB,
            cvcuda.Format.RGBA8,
            cvcuda.Format.RGB8,
            4,
            3,
        ),
        "RGB2GRAY": (
            cvcuda.ColorConversion.RGB2GRAY,
            cvcuda.Format.RGB8,
            cvcuda.Format.Y8,
            3,
            1,
        ),
        "GRAY2RGB": (
            cvcuda.ColorConversion.GRAY2RGB,
            cvcuda.Format.Y8,
            cvcuda.Format.RGB8,
            1,
            3,
        ),
        "RGB2HSV": (
            cvcuda.ColorConversion.RGB2HSV,
            cvcuda.Format.RGB8,
            cvcuda.Format.HSV8,
            3,
            3,
        ),
        "HSV2RGB": (
            cvcuda.ColorConversion.HSV2RGB,
            cvcuda.Format.HSV8,
            cvcuda.Format.RGB8,
            3,
            3,
        ),
        "BGR2Lab": (
            cvcuda.ColorConversion.BGR2Lab,
            cvcuda.Format.BGR8,
            cvcuda.Format.LAB8,
            3,
            3,
        ),
        "RGB2Lab": (
            cvcuda.ColorConversion.RGB2Lab,
            cvcuda.Format.RGB8,
            cvcuda.Format.LAB8,
            3,
            3,
        ),
        "Lab2BGR": (
            cvcuda.ColorConversion.Lab2BGR,
            cvcuda.Format.LAB8,
            cvcuda.Format.BGR8,
            3,
            3,
        ),
        "Lab2RGB": (
            cvcuda.ColorConversion.Lab2RGB,
            cvcuda.Format.LAB8,
            cvcuda.Format.RGB8,
            3,
            3,
        ),
        "LBGR2Lab": (
            cvcuda.ColorConversion.LBGR2Lab,
            cvcuda.Format.BGR8,
            cvcuda.Format.LAB8,
            3,
            3,
        ),
        "LRGB2Lab": (
            cvcuda.ColorConversion.LRGB2Lab,
            cvcuda.Format.RGB8,
            cvcuda.Format.LAB8,
            3,
            3,
        ),
        "Lab2LBGR": (
            cvcuda.ColorConversion.Lab2LBGR,
            cvcuda.Format.LAB8,
            cvcuda.Format.BGR8,
            3,
            3,
        ),
        "Lab2LRGB": (
            cvcuda.ColorConversion.Lab2LRGB,
            cvcuda.Format.LAB8,
            cvcuda.Format.RGB8,
            3,
            3,
        ),
        "RGB2YUV": (
            cvcuda.ColorConversion.RGB2YUV,
            cvcuda.Format.RGB8,
            cvcuda.Format.YUV8p,
            3,
            3,
        ),
        "YUV2RGB": (
            cvcuda.ColorConversion.YUV2RGB,
            cvcuda.Format.YUV8p,
            cvcuda.Format.RGB8,
            3,
            3,
        ),
        "RGB2YUV_NV12": (
            cvcuda.ColorConversion.RGB2YUV_NV12,
            cvcuda.Format.RGB8,
            cvcuda.Format.NV12,
            3,
            1.5,
        ),
        "YUV2RGB_NV12": (
            cvcuda.ColorConversion.YUV2RGB_NV12,
            cvcuda.Format.NV12,
            cvcuda.Format.RGB8,
            1.5,
            3,
        ),
    }

    if alpha_conversion:
        channels = 2 if "LA" in code_str else 4
        alpha_format = (
            get_format_from_dtype(dtype_str, 2)
            if channels == 2
            else cvcuda.Format.RGBA8
        )
        return (
            getattr(cvcuda.ColorConversion, code_str),
            alpha_format,
            alpha_format,
            channels,
            channels,
        )
    return code_map[code_str]


def _unsupported_reason(
    dtype, in_format, out_format, in_bpp, out_bpp, layout, input_kind
):
    formats = (in_format, out_format)
    if cvcuda.Format.NV12 in formats and dtype != cvcuda.Type.U8:
        return "NV12 CvtColor benchmarks support only U8"
    if layout == "NCHW_FAKE" and input_kind == "VarShape":
        return "Fake-planar (NCHW_FAKE) CvtColor benchmark is tensor-only"
    if layout != "NHWC" and (in_bpp != int(in_bpp) or out_bpp != int(out_bpp)):
        return "Skipping subsampled YUV CvtColor formats for planar benchmarks"
    return None


def _tensor_shape(shape, channels, img_format, planar):
    samples, height, width = shape
    if planar:
        return samples, int(channels), height, width
    if img_format == cvcuda.Format.NV12:
        return samples, height * 3 // 2, width, 1
    return samples, height, width, int(channels)


def _tensor_inputs(shape, dtype, device_id, layout, formats, channels, input_fill):
    planar = layout != "NHWC"
    tensor_layout = "NCHW" if planar else "NHWC"
    src = create_tensor(
        _tensor_shape(shape, channels[0], formats[0], planar),
        dtype,
        device_id,
        layout=tensor_layout,
        fill_mode=input_fill,
    )
    inter_src = inter_dst = None
    if layout == "NCHW_FAKE":
        inter_src = create_tensor(
            _tensor_shape(shape, channels[0], formats[0], False),
            dtype,
            device_id,
            layout="NHWC",
            fill_mode=0,
        )
        inter_dst = create_tensor(
            _tensor_shape(shape, channels[1], formats[1], False),
            dtype,
            device_id,
            layout="NHWC",
            fill_mode=0,
        )
    dst = create_tensor(
        _tensor_shape(shape, channels[1], formats[1], planar),
        dtype,
        device_id,
        layout=tensor_layout,
        fill_mode=0,
    )
    return src, dst, inter_src, inter_dst


def _varshape_formats(formats, dtype_str, channels, planar, code_str):
    if any(
        img_format in (cvcuda.Format.NV12, cvcuda.Format.YUV8p)
        for img_format in formats
    ):
        raise ValueError(
            "Skipping formats that have subsampled planes for the varshape benchmark"
        )
    if get_dtype(dtype_str) != cvcuda.Type.U8:
        return tuple(
            _format_for_dtype(img_format, dtype_str, count, planar)
            for img_format, count in zip(formats, channels)
        )
    if not planar:
        return formats
    if code_str in ("LA2mLA", "mLA2LA"):
        alpha_format = get_format_from_dtype(dtype_str, 2, planar=True)
        return alpha_format, alpha_format
    return tuple(_planar_format(img_format) for img_format in formats)


def _image_inputs(shape, dtype, device_id, formats, channels, input_fill):
    samples, height, width = shape
    src_batch = cvcuda.ImageBatchVarShape(samples)
    dst_batch = cvcuda.ImageBatchVarShape(samples)
    src = create_image_batch_varshape(
        (samples, height, width, int(channels[0])),
        0,
        formats[0],
        dtype,
        device_id,
        fill_mode=input_fill,
        batch=src_batch,
    )
    dst = create_image_batch_varshape(
        (samples, height, width, int(channels[1])),
        0,
        formats[1],
        dtype,
        device_id,
        fill_mode=0,
        batch=dst_batch,
    )
    return src, dst


def _set_alpha_endpoints(src, input_kind, layout, width):
    import cupy as cp

    if input_kind == "Tensor":
        source_view = cp.asarray(src.cuda())[0]
    else:
        source_view = cp.asarray(next(iter(src)).cuda())
    alpha = source_view[..., -1] if layout == "NHWC" else source_view[-1, ...]
    alpha[0, 0] = 0
    if width > 1:
        alpha[0, 1] = 255
    cp.cuda.get_current_stream().synchronize()


def cvtcolor(state):
    """CvtColor operator benchmark matching C++ BenchCvtColor.cpp"""

    shape = parse_shape(state.get_string("shape"))
    dtype_str = state.get_string("InOutDataType")
    dtype = get_dtype(dtype_str)
    code_str = state.get_string("code")
    input_kind = get_input_kind(state.get_string("inputKind"))
    layout = _get_layout(state)
    if layout is None:
        return None
    device_id = state.get_device()
    if code_str.endswith("_BT601_LIMITED") and dtype != cvcuda.Type.U8:
        state.skip("BT.601 limited-range CvtColor benchmarks support only U8")
        return None
    alpha_conversion = code_str in ("RGBA2mRGBA", "mRGBA2RGBA", "LA2mLA", "mLA2LA")
    if alpha_conversion and dtype != cvcuda.Type.U8:
        state.skip("Alpha CvtColor benchmarks support only U8")
        return None
    code, in_format, out_format, in_bpp, out_bpp = _conversion_formats(
        code_str, dtype_str, alpha_conversion
    )
    reason = _unsupported_reason(
        dtype, in_format, out_format, in_bpp, out_bpp, layout, input_kind
    )
    if reason:
        state.skip(reason)
        return None
    input_fill = "lcg" if alpha_conversion else "checkerboard"
    samples, height, width = shape
    dtype_size = get_dtype_size(dtype)
    src_bytes = int(samples * height * width * in_bpp * dtype_size)
    dst_bytes = int(samples * height * width * out_bpp * dtype_size)
    is_fake_planar = layout == "NCHW_FAKE"
    if is_fake_planar:
        state.add_global_memory_reads(2 * src_bytes + dst_bytes)
        state.add_global_memory_writes(src_bytes + 2 * dst_bytes)
    else:
        state.add_global_memory_reads(src_bytes)
        state.add_global_memory_writes(dst_bytes)
    formats = in_format, out_format
    channels = in_bpp, out_bpp
    if input_kind == "Tensor":
        src, dst, inter_src, inter_dst = _tensor_inputs(
            shape, dtype, device_id, layout, formats, channels, input_fill
        )
    else:
        try:
            formats = _varshape_formats(
                formats, dtype_str, channels, layout == "NCHW", code_str
            )
        except ValueError as exc:
            state.skip(str(exc))
            return None
        src, dst = _image_inputs(shape, dtype, device_id, formats, channels, input_fill)
    if alpha_conversion:
        _set_alpha_endpoints(src, input_kind, layout, width)

    get_stream = create_stream_cache()

    if is_fake_planar:

        def run_fake(launch):
            stream = get_stream(launch)
            cvcuda.reformat_into(inter_src, src, stream=stream)
            cvcuda.cvtcolor_into(inter_dst, inter_src, code, stream=stream)
            cvcuda.reformat_into(dst, inter_dst, stream=stream)

        return run_fake

    def run(launch):
        cvcuda.cvtcolor_into(dst, src, code, stream=get_stream(launch))

    return run


if __name__ == "__main__":
    run_benchmark("cvtcolor", cvtcolor)

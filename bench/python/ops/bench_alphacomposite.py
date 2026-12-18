#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""CV-CUDA AlphaComposite benchmark matching BenchAlphaComposite.cpp."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cvcuda  # noqa: E402
import cupy as cp  # noqa: E402
from python_bench_utils import (  # noqa: E402
    get_input_kind,
    parse_shape,
    get_dtype,
    get_dtype_size,
    get_num_channels,
    create_tensor,
    create_image_batch_varshape,
    create_stream_cache,
    run_benchmark,
)


def _input_values(shape, planar, foreground, sample_offset=0):
    batch, height, width, channels = shape
    pixel = cp.arange(batch * height * width, dtype=cp.uint32)
    pixel = pixel.reshape(batch, height, width) + sample_offset * height * width
    channel = cp.arange(channels, dtype=cp.uint32)
    values = pixel[..., None] * 37 + channel * 61 + (109 if foreground else 23)
    values[..., -1] = pixel * 73 + 19 if foreground else (pixel >> 8) * 151 + 47
    values = values.astype(cp.uint8)
    return values.transpose(0, 3, 1, 2) if planar else values


def _create_inputs(shape, dtype, device_id, layout, input_kind):
    batch, height, width, num_channels = shape
    if input_kind == "Tensor":
        tensor_layout = "NHWC" if layout == "NHWC" else "NCHW"
        tensor_shape = (
            shape if tensor_layout == "NHWC" else (batch, num_channels, height, width)
        )
        background = create_tensor(
            tensor_shape, dtype, device_id, layout=tensor_layout, fill_mode=0
        )
        foreground = create_tensor(
            tensor_shape, dtype, device_id, layout=tensor_layout, fill_mode=0
        )
        dst = create_tensor(
            tensor_shape, dtype, device_id, layout=tensor_layout, fill_mode=0
        )
    else:
        format_name = ("LA8" if num_channels == 2 else "RGBA8") + (
            "p" if layout == "NCHW" else ""
        )
        img_format = getattr(cvcuda.Format, format_name).with_alpha_type(
            cvcuda.AlphaType.UNASSOCIATED
        )
        background = create_image_batch_varshape(
            shape, 0, img_format, dtype, device_id, fill_mode=0
        )
        foreground = create_image_batch_varshape(
            shape, 0, img_format, dtype, device_id, fill_mode=0
        )
        dst = create_image_batch_varshape(
            shape, 0, img_format, dtype, device_id, fill_mode=0
        )
    return background, foreground, dst


def _fill_inputs(background, foreground, shape, planar, input_kind):
    if input_kind == "Tensor":
        for image, is_foreground in ((background, False), (foreground, True)):
            cp.asarray(image.cuda())[...] = _input_values(shape, planar, is_foreground)
    else:
        _, height, width, num_channels = shape
        for batch, is_foreground in ((background, False), (foreground, True)):
            for sample, image in enumerate(batch):
                cp.asarray(image.cuda())[...] = _input_values(
                    (1, height, width, num_channels), planar, is_foreground, sample
                )[0]


def alphacomposite(state):
    """Straight-alpha U8 composition with native and conversion-based layouts."""

    N, H, W = parse_shape(state.get_string("shape"))
    dtype_str = state.get_string("InOutDataType")
    try:
        layout = state.get_string("layout")
    except Exception:
        layout = "NHWC"
    input_kind = get_input_kind(state.get_string("inputKind"))
    device_id = state.get_device()

    if dtype_str not in ("uchar2", "uchar4"):
        state.skip("AlphaComposite benchmark supports only uchar2 and uchar4")
        return None
    if layout not in ("NHWC", "NCHW", "NCHW_FAKE"):
        state.skip("AlphaComposite benchmark supports only NHWC, NCHW, and NCHW_FAKE")
        return None
    fake_planar = layout == "NCHW_FAKE"
    if fake_planar and input_kind != "Tensor":
        state.skip("Fake-planar AlphaComposite benchmark is tensor-only")
        return None

    dtype = get_dtype(dtype_str)
    num_channels = get_num_channels(dtype_str)
    dtype_size = get_dtype_size(dtype_str)
    bytes_ = N * H * W * dtype_size
    state.add_global_memory_reads((5 if fake_planar else 2) * bytes_)
    state.add_global_memory_writes((4 if fake_planar else 1) * bytes_)

    get_stream = create_stream_cache()

    shape = (N, H, W, num_channels)
    background, foreground, dst = _create_inputs(
        shape, dtype, device_id, layout, input_kind
    )
    _fill_inputs(background, foreground, shape, layout != "NHWC", input_kind)
    inter_background, inter_foreground, inter_dst = background, foreground, dst
    if fake_planar:
        inter_background, inter_foreground, inter_dst = _create_inputs(
            shape, dtype, device_id, "NHWC", input_kind
        )

    foreground_view = (
        cp.asarray(foreground.cuda())[0]
        if input_kind == "Tensor"
        else cp.asarray(next(iter(foreground)).cuda())
    )
    alpha = foreground_view[..., -1] if layout == "NHWC" else foreground_view[-1, ...]
    alpha[0, 0] = 0
    alpha[0, 1] = 255
    cp.cuda.get_current_stream().synchronize()

    def run(launch):
        stream = get_stream(launch)
        if fake_planar:
            cvcuda.reformat_into(inter_background, background, stream=stream)
            cvcuda.reformat_into(inter_foreground, foreground, stream=stream)
        cvcuda.alpha_composite_into(
            inter_dst,
            inter_background,
            inter_foreground,
            stream=stream,
        )
        if fake_planar:
            cvcuda.reformat_into(dst, inter_dst, stream=stream)

    return run


if __name__ == "__main__":
    run_benchmark("alphacomposite", alphacomposite)

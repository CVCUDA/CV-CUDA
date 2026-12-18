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

"""CV-CUDA PillowResize operator benchmark - Python equivalent of BenchPillowResize.cpp"""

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
    get_resize_output_shape,
    get_num_channels,
    get_format_from_dtype,
    get_interpolation_type,
    create_tensor,
    create_image_batch_varshape,
    create_stream_cache,
    run_benchmark,
    _checkerboard_fill_image,
)


def _string_axis(state, name, default):
    return state.get_string_or_default(name, default)


def _pillow_box(width, height, profile, sample=0):
    if profile == "FULL":
        return None
    if profile not in ("FRACTIONAL", "PER_IMAGE"):
        raise ValueError("Unknown PillowResize benchmark box")
    inset = 0.1 + ((sample % 4) * 0.01 if profile == "PER_IMAGE" else 0)
    return (
        width * inset + 0.25,
        height * inset + 0.25,
        width * (1 - inset) - 0.25,
        height * (1 - inset) - 0.25,
    )


def _pillow_tensor(shape, dtype, device, layout, storage, fill_mode):
    if storage == "Native":
        if fill_mode is None:
            return cvcuda.Tensor(shape, dtype, layout)
        return create_tensor(
            shape,
            dtype,
            device,
            layout=layout,
            fill_mode=fill_mode,
            native_allocation=True,
        )
    if storage != "Padded":
        raise ValueError("Unknown PillowResize benchmark storage")
    width_axis = 3 if layout == "NCHW" else 2
    padded = list(shape)
    padded[width_axis] += 16
    owner = (
        cvcuda.Tensor(tuple(padded), dtype, layout)
        if fill_mode is None
        else create_tensor(
            tuple(padded),
            dtype,
            device,
            layout=layout,
            fill_mode=fill_mode,
            native_allocation=True,
        )
    )
    slices = [slice(None)] * 4
    slices[width_axis] = slice(1, shape[width_axis] + 1)
    return cvcuda.as_tensor(cp.asarray(owner.cuda())[tuple(slices)], layout)


def _bound_source(source, dtype, mode):
    high = 128 if dtype == cvcuda.Type.U8 and mode != "1" else 1024
    if dtype not in (cvcuda.Type.U8, cvcuda.Type.S32) or mode == "1":
        return
    images = [source] if isinstance(source, cvcuda.Tensor) else source
    for image in images:
        exported = image.cuda()
        for plane in exported if isinstance(exported, list) else [exported]:
            array = cp.from_dlpack(plane)
            cp.minimum(array, high, out=array)
    cp.cuda.get_current_stream().synchronize()


def _pillowresize_tensor(
    state, shape, output_shape, img_format, interp, options, get_stream
):
    dtype_str = state.get_string("InOutDataType")
    dtype = get_dtype(dtype_str)
    num_channels = get_num_channels(dtype_str)
    device_id = state.get_device()
    layout = _string_axis(state, "layout", "NHWC")
    storage = _string_axis(state, "storage", "Native")
    mode = _string_axis(state, "mode", "LEGACY")
    N, H, W = shape
    _, dst_height, dst_width = output_shape
    if layout == "NCHW_FAKE":
        src = create_tensor(
            (N, num_channels, H, W),
            dtype,
            device_id,
            layout="NCHW",
            fill_mode="checkerboard",
            native_allocation=True,
        )
        inter_src = cvcuda.Tensor((N, H, W, num_channels), dtype, "NHWC")
        inter_dst = cvcuda.Tensor(
            (N, dst_height, dst_width, num_channels), dtype, "NHWC"
        )
        dst = cvcuda.Tensor((N, num_channels, dst_height, dst_width), dtype, "NCHW")

        def run_fake(launch):
            stream = get_stream(launch)
            cvcuda.reformat_into(inter_src, src, stream=stream)
            cvcuda.pillowresize_into(
                inter_dst, inter_src, img_format, interp, stream=stream, **options
            )
            cvcuda.reformat_into(dst, inter_dst, stream=stream)

        if options:
            _bound_source(src, dtype, mode)
        return run_fake

    # Channels come from the dtype (e.g. uchar3/float3 -> 3); planar (NCHW) puts the channel dimension
    # before the spatial dims, interleaved (NHWC) after.
    def shaped(height, width):
        return (
            (N, num_channels, height, width)
            if layout == "NCHW"
            else (N, height, width, num_channels)
        )

    src = _pillow_tensor(
        shaped(H, W), dtype, device_id, layout, storage, "checkerboard"
    )
    dst = _pillow_tensor(
        shaped(dst_height, dst_width), dtype, device_id, layout, storage, None
    )
    if options:
        _bound_source(src, dtype, mode)

    def run(launch):
        stream = get_stream(launch)
        cvcuda.pillowresize_into(dst, src, img_format, interp, stream=stream, **options)

    return run


def _pillow_uniform_batch(shape, img_format, dtype, device, fill_mode):
    count, height, width, channels = shape
    planar = img_format.planes > 1
    layout = "NCHW" if planar else "NHWC"
    tensor_shape = (
        (count, channels, height, width) if planar else (count, height, width, channels)
    )
    batch = cvcuda.ImageBatchVarShape(count)
    with cp.cuda.Device(device):
        owner = cvcuda.Tensor(tensor_shape, dtype, layout)
        array = cp.asarray(owner.cuda())
        for sample in range(count):
            planes = (
                [
                    array[sample, channel].reshape(height, width, 1)
                    for channel in range(channels)
                ]
                if planar
                else [array[sample]]
            )
            for plane in planes:
                if fill_mode == "checkerboard":
                    _checkerboard_fill_image(plane)
                else:
                    plane.fill(fill_mode)
            batch.pushback(cvcuda.as_image(planes if planar else planes[0], img_format))
        cp.cuda.get_current_stream().synchronize()
    return batch, owner


def _pillowresize_varshape(
    state, shape, output_shape, img_format, interp, options, get_stream
):
    dtype_str = state.get_string("InOutDataType")
    dtype = get_dtype(dtype_str)
    num_channels = get_num_channels(dtype_str)
    device_id = state.get_device()
    variation = int(_string_axis(state, "sizeVariation", "0"))
    mode = _string_axis(state, "mode", "LEGACY")
    box_profile = _string_axis(state, "box", "FULL")
    N, H, W = shape
    _, dst_height, dst_width = output_shape
    owners = None
    if (
        options
        and img_format.planes == 3
        and variation == 0
        and box_profile != "PER_IMAGE"
    ):
        src, src_owner = _pillow_uniform_batch(
            (N, H, W, num_channels), img_format, dtype, device_id, "checkerboard"
        )
        dst, dst_owner = _pillow_uniform_batch(
            (N, dst_height, dst_width, num_channels), img_format, dtype, device_id, 0
        )
        owners = (src_owner, dst_owner)
    else:
        src = cvcuda.ImageBatchVarShape(N)
        dst = cvcuda.ImageBatchVarShape(N)
        src = create_image_batch_varshape(
            (N, H, W, num_channels),
            variation,
            img_format,
            dtype=dtype,
            device=device_id,
            fill_mode="checkerboard",
            batch=src,
        )
        dst = create_image_batch_varshape(
            (N, dst_height, dst_width, num_channels),
            0,
            img_format,
            dtype=dtype,
            device=device_id,
            fill_mode=0,
            batch=dst,
        )
    if options:
        _bound_source(src, dtype, mode)
        if box_profile == "PER_IMAGE":
            options["box"] = [
                _pillow_box(image.size[0], image.size[1], box_profile, sample)
                for sample, image in enumerate(src)
            ]

    def run(launch, owners=owners):
        stream = get_stream(launch)
        cvcuda.pillowresize_into(dst, src, interp, stream=stream, **options)

    return run


def pillowresize(state):
    """PillowResize operator benchmark matching C++ BenchPillowResize.cpp"""

    shape = parse_shape(state.get_string("shape"))
    dtype_str = state.get_string("InOutDataType")
    num_channels = get_num_channels(dtype_str)
    resize_type = state.get_string("resizeType")
    interpolation = state.get_string("interpolation")
    interp = (
        None if interpolation == "DEFAULT" else get_interpolation_type(interpolation)
    )
    input_kind = get_input_kind(state.get_string("inputKind"))
    mode = _string_axis(state, "mode", "LEGACY")
    box_profile = _string_axis(state, "box", "FULL")
    gap = _string_axis(state, "reducingGap", "NONE")
    options = {}
    if mode != "LEGACY":
        options = {
            "mode": {
                "I16": "I;16",
                "I16L": "I;16L",
                "I16B": "I;16B",
                "I16N": "I;16N",
            }.get(mode, mode),
            "reducing_gap": None if gap == "NONE" else float(gap),
        }

    # The layout axis is optional; profiles without it default to interleaved NHWC.
    layout = _string_axis(state, "layout", "NHWC")

    if layout not in ("NHWC", "NCHW", "NCHW_FAKE"):
        state.skip(
            "PillowResize benchmark supports only NHWC, NCHW, and NCHW_FAKE layouts"
        )
        return None

    is_planar = layout == "NCHW"
    is_fake_planar = layout == "NCHW_FAKE"
    # NCHW_FAKE ("fake planar") is a tensor-only comparison path.
    if is_fake_planar and input_kind != "Tensor":
        state.skip("Fake-planar (NCHW_FAKE) PillowResize benchmark is tensor-only")
        return None

    N, H, W = shape
    if options:
        options["box"] = (
            [_pillow_box(W, H, box_profile, sample) for sample in range(N)]
            if box_profile == "PER_IMAGE"
            else _pillow_box(W, H, box_profile)
        )

    try:
        output_shape = get_resize_output_shape(shape, resize_type)
    except ValueError as error:
        state.skip(str(error))
        return None

    _, dst_height, dst_width = output_shape
    dtype_size = get_dtype_size(dtype_str)
    src_bytes = N * H * W * dtype_size
    dst_bytes = N * dst_height * dst_width * dtype_size
    if is_fake_planar:
        # reformat(NCHW->NHWC) + resize + reformat(NHWC->NCHW)
        state.add_global_memory_reads(2 * src_bytes + dst_bytes)
        state.add_global_memory_writes(src_bytes + 2 * dst_bytes)
    else:
        state.add_global_memory_reads(src_bytes)
        state.add_global_memory_writes(dst_bytes)

    # Workspace/image format carries the channel count (and planar vs interleaved layout); the tensor
    # path needs it for getWorkspaceRequirements. Matches BenchPillowResize.cpp.
    img_format = get_format_from_dtype(dtype_str, num_channels, planar=is_planar)

    get_stream = create_stream_cache()

    if input_kind == "Tensor":
        return _pillowresize_tensor(
            state,
            shape,
            output_shape,
            img_format,
            interp,
            options,
            get_stream,
        )
    return _pillowresize_varshape(
        state,
        shape,
        output_shape,
        img_format,
        interp,
        options,
        get_stream,
    )


if __name__ == "__main__":
    run_benchmark("pillowresize", pillowresize)

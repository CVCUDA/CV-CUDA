#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cvcuda  # noqa: E402
from python_bench_utils import (  # noqa: E402
    create_image_batch_varshape,
    create_stream_cache,
    create_tensor,
    get_num_channels,
    parse_shape,
    run_benchmark,
)


def _paste_tensor(shape, channels, layout, mode, device, stream_for):
    batch, height, width = shape
    planar, fake = layout == "NCHW", layout == "NCHW_FAKE"
    masked, fill = mode == "masked", mode == "fill"
    native_layout = "NCHW" if planar else "NHWC"
    shape = (
        (batch, channels, height, width) if planar else (batch, height, width, channels)
    )
    mask_shape = (batch, 1, height, width) if planar else (batch, height, width, 1)
    background = create_tensor(
        shape,
        cvcuda.Type.U8,
        device,
        layout=native_layout,
        fill_mode="checkerboard",
    )
    source = (
        None
        if fill
        else create_tensor(
            shape,
            cvcuda.Type.U8,
            device,
            layout=native_layout,
            fill_mode="checkerboard",
        )
    )
    mask = (
        create_tensor(
            mask_shape,
            cvcuda.Type.U8,
            device,
            layout=native_layout,
            fill_mode="lcg",
        )
        if masked
        else None
    )
    out = create_tensor(
        shape, cvcuda.Type.U8, device, layout=native_layout, fill_mode=0
    )
    if fake:
        planar_shape = (batch, channels, height, width)
        planar_bg = create_tensor(
            planar_shape,
            cvcuda.Type.U8,
            device,
            layout="NCHW",
            fill_mode="checkerboard",
        )
        planar_src = create_tensor(
            planar_shape,
            cvcuda.Type.U8,
            device,
            layout="NCHW",
            fill_mode="checkerboard",
        )
        planar_mask = create_tensor(
            (batch, 1, height, width),
            cvcuda.Type.U8,
            device,
            layout="NCHW",
            fill_mode="lcg",
        )
        planar_out = create_tensor(
            planar_shape, cvcuda.Type.U8, device, layout="NCHW", fill_mode=0
        )

        def run(launch):
            stream = stream_for(launch)
            cvcuda.reformat_into(background, planar_bg, stream=stream)
            cvcuda.reformat_into(source, planar_src, stream=stream)
            cvcuda.reformat_into(mask, planar_mask, stream=stream)
            cvcuda.paste_into(out, background, source, mask=mask, stream=stream)
            cvcuda.reformat_into(planar_out, out, stream=stream)

        return run
    color = 23 if channels == 1 else tuple(range(23, 23 + channels))

    def run(launch):
        cvcuda.paste_into(
            out,
            background,
            color if fill else source,
            mask=mask if masked else None,
            stream=stream_for(launch),
        )

    return run


def paste(state):
    batch, height, width = parse_shape(state.get_string("shape"))
    channels = get_num_channels(state.get_string("InOutDataType"))
    layout, mode = state.get_string("layout"), state.get_string("mode")
    kind, device = state.get_string("inputKind"), state.get_device()
    planar, fake = layout == "NCHW", layout == "NCHW_FAKE"
    masked, fill = mode == "masked", mode == "fill"
    size = batch * height * width * channels
    state.add_global_memory_reads(
        size * (1 if fill else 2)
        + (size // channels if masked else 0)
        + (size * 3 + size // channels if fake else 0)
    )
    state.add_global_memory_writes(
        size * (4 if fake else 1) + (size // channels if fake else 0)
    )
    stream_for = create_stream_cache()
    if kind == "Tensor":
        return _paste_tensor(
            (batch, height, width), channels, layout, mode, device, stream_for
        )
    associated = (
        cvcuda.Format.RGBA8.value ^ cvcuda.Format.RGBA8_UNASSOCIATED_ALPHA.value
    )
    image_format = getattr(
        cvcuda.Format,
        ("RGBA8" if channels == 4 else "RGB8") + ("p" if planar else ""),
    )
    image_format = cvcuda.Format(image_format.value | associated)
    shape = (batch, height, width, channels)
    background = create_image_batch_varshape(
        shape, 0, image_format, device=device, fill_mode=17
    )
    source = create_image_batch_varshape(
        shape, 0, image_format, device=device, fill_mode=201
    )
    mask = create_image_batch_varshape(
        (batch, height, width, 1),
        0,
        cvcuda.Format.U8,
        device=device,
        fill_mode="lcg",
    )
    out = create_image_batch_varshape(
        shape, 0, image_format, device=device, fill_mode=0
    )
    color = 23 if channels == 1 else tuple(range(23, 23 + channels))

    def run(launch):
        cvcuda.paste_into(
            out,
            background,
            color if fill else source,
            mask=mask if masked else None,
            stream=stream_for(launch),
        )

    return run


if __name__ == "__main__":
    run_benchmark("paste", paste)

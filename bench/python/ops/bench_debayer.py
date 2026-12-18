#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cvcuda  # noqa: E402
from python_bench_utils import (  # noqa: E402
    create_tensor,
    create_image_batch_varshape,
    create_stream_cache,
    get_dtype,
    get_dtype_size,
    get_input_kind,
    parse_shape,
    run_benchmark,
)


def _debayer_benchmark(source, output, positions, get_stream):
    def run(launch):
        cvcuda.debayer_into(output, source, positions, stream=get_stream(launch))

    return run


def _fake_planar_benchmark(source, output, shape, dtype, positions, get_stream):
    samples, height, width = shape
    inter_source = cvcuda.Tensor((samples, height, width, 1), dtype, "NHWC")
    inter_output = cvcuda.Tensor((samples, height, width, 3), dtype, "NHWC")

    def run(launch):
        stream = get_stream(launch)
        cvcuda.reformat_into(inter_source, source, stream=stream)
        cvcuda.debayer_into(inter_output, inter_source, positions, stream=stream)
        cvcuda.reformat_into(output, inter_output, stream=stream)

    return run


def _tensor_benchmark(shape, dtype, device, planar, fake, positions, get_stream):
    samples, height, width = shape
    layout = "NCHW" if planar else "NHWC"
    source_shape = (
        (samples, 1, height, width) if planar else (samples, height, width, 1)
    )
    source = create_tensor(
        source_shape,
        dtype,
        device,
        layout=layout,
        fill_mode="checkerboard",
        native_allocation=True,
    )
    output_shape = (
        (samples, 3, height, width) if planar else (samples, height, width, 3)
    )
    output = cvcuda.Tensor(output_shape, dtype, layout)
    if fake:
        return _fake_planar_benchmark(
            source, output, shape, dtype, positions, get_stream
        )
    return _debayer_benchmark(source, output, positions, get_stream)


def debayer(state):
    shape = parse_shape(state.get_string("shape"))
    samples, height, width = shape
    dtype_name = state.get_string("InOutDataType")
    dtype = get_dtype(dtype_name)
    layout = state.get_string("layout")
    kind = get_input_kind(state.get_string("inputKind"))
    pattern = state.get_string("pattern")
    names = ("BGGR", "GBRG", "GRBG", "RGGB")
    positions = (
        [(index % 4 // 2, index % 2) for index in range(samples)]
        if pattern == "MIXED"
        else divmod(names.index(pattern), 2)
    )
    fake = layout == "NCHW_FAKE"
    planar = layout == "NCHW" or fake
    if layout not in ("NHWC", "NCHW", "NCHW_FAKE") or (fake and kind != "Tensor"):
        state.skip("Unsupported Debayer benchmark layout/container combination")
        return None
    total_bytes = samples * height * width * get_dtype_size(dtype_name)
    state.add_global_memory_reads(total_bytes * (5 if fake else 1))
    state.add_global_memory_writes(total_bytes * (7 if fake else 3))
    device = state.get_device()
    get_stream = create_stream_cache()
    if kind == "Tensor":
        return _tensor_benchmark(
            shape, dtype, device, planar, fake, positions, get_stream
        )
    source = create_image_batch_varshape(
        (samples, height, width, 1),
        0,
        cvcuda.Format.U8 if dtype_name == "uint8" else cvcuda.Format.U16,
        dtype,
        device,
        fill_mode="checkerboard",
    )
    output = cvcuda.debayer(source, positions, layout="CHW" if planar else "HWC")
    return _debayer_benchmark(source, output, positions, get_stream)


if __name__ == "__main__":
    run_benchmark("debayer", debayer)

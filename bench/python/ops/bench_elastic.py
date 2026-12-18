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

"""CV-CUDA Elastic operator benchmark - Python equivalent of BenchElastic.cpp"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cupy as cp  # noqa: E402
import cvcuda  # noqa: E402
from python_bench_utils import (  # noqa: E402
    get_input_kind,
    get_interpolation_type,
    parse_shape,
    get_dtype,
    get_dtype_size,
    get_num_channels,
    get_format_from_dtype,
    create_tensor,
    create_image_batch_varshape,
    create_stream_cache,
    run_benchmark,
)


def make_displacement(h, w):
    """Smooth (1, H, W, 2) field of about +-4 pixels, matching BenchElastic.cpp."""
    y = cp.arange(h, dtype=cp.float32)[:, None]
    x = cp.arange(w, dtype=cp.float32)[None, :]
    d = cp.empty((1, h, w, 2), dtype=cp.float32)
    d[0, :, :, 0] = cp.float32(8.0 / w) * cp.sin(
        cp.float32(0.031) * y + cp.float32(0.017) * x
    )
    d[0, :, :, 1] = cp.float32(8.0 / h) * cp.cos(
        cp.float32(0.023) * x - cp.float32(0.029) * y
    )
    return cvcuda.as_tensor(d, "NHWC")


def elastic(state):
    """Elastic operator benchmark matching C++ BenchElastic.cpp"""

    N, H, W = parse_shape(state.get_string("shape"))
    dtype_str = state.get_string("InOutDataType")
    dtype = get_dtype(dtype_str)
    num_channels = get_num_channels(dtype_str)
    try:
        layout = state.get_string("layout")
    except Exception:
        layout = "NHWC"
    input_kind = get_input_kind(state.get_string("inputKind"))
    interp = get_interpolation_type(state.get_string("interp"))
    fill = 7.0 if state.get_string("fill") == "CONSTANT" else None
    device_id = state.get_device()

    if layout not in ("NHWC", "NCHW", "NCHW_FAKE"):
        state.skip("Elastic benchmark supports only NHWC, NCHW, and NCHW_FAKE layouts")
        return None
    is_planar = layout == "NCHW"
    is_fake_planar = layout == "NCHW_FAKE"
    if is_fake_planar and input_kind == "VarShape":
        state.skip("Fake-planar (NCHW_FAKE) elastic benchmark is tensor-only")
        return None

    bytes_ = N * H * W * get_dtype_size(dtype_str)
    passes = 3 if is_fake_planar else 1
    state.add_global_memory_reads(passes * bytes_ + H * W * 2 * 4)
    state.add_global_memory_writes(passes * bytes_)

    get_stream = create_stream_cache()
    disp = make_displacement(H, W)

    if is_fake_planar:
        planar = (N, num_channels, H, W)
        inter = (N, H, W, num_channels)
        src = create_tensor(
            planar, dtype, device_id, layout="NCHW", fill_mode="checkerboard"
        )
        inter_src = create_tensor(inter, dtype, device_id, layout="NHWC", fill_mode=0)
        inter_dst = create_tensor(inter, dtype, device_id, layout="NHWC", fill_mode=0)
        dst = create_tensor(planar, dtype, device_id, layout="NCHW", fill_mode=0)

        def run_fake(launch):
            stream = get_stream(launch)
            cvcuda.reformat_into(inter_src, src, stream=stream)
            cvcuda.elastic_into(inter_dst, inter_src, disp, interp, fill, stream=stream)
            cvcuda.reformat_into(dst, inter_dst, stream=stream)

        return run_fake

    if input_kind == "Tensor":
        shape = (N, num_channels, H, W) if is_planar else (N, H, W, num_channels)
        src = create_tensor(
            shape, dtype, device_id, layout=layout, fill_mode="checkerboard"
        )
        dst = create_tensor(shape, dtype, device_id, layout=layout, fill_mode=0)
    else:
        img_format = get_format_from_dtype(dtype_str, num_channels, planar=is_planar)
        src = create_image_batch_varshape(
            (N, H, W, num_channels),
            0,
            img_format,
            dtype,
            device_id,
            fill_mode="checkerboard",
        )
        dst = create_image_batch_varshape(
            (N, H, W, num_channels), 0, img_format, dtype, device_id, fill_mode=0
        )

    def run(launch):
        cvcuda.elastic_into(dst, src, disp, interp, fill, stream=get_stream(launch))

    return run


if __name__ == "__main__":
    run_benchmark("elastic", elastic)
